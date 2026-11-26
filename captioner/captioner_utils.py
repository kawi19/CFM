import argparse
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import cfm
from cfm.arg_parser import get_default_parser
from cfm.cfm import CFM
from cfm.utils import common_init, get_img_model
from dictionary_learning.utils import load_dictionary


ATTN_HELP = "Gemma attention: sdpa, eager or flash_attention_2 (needs flash-attn); caption with the one the checkpoint was trained with"


def cfm_sae_dir():
	cfm_args = get_default_parser().parse_args([])
	common_init(cfm_args, disable_make_dirs=True)
	return Path(cfm.__file__).resolve().parents[1] / cfm_args.save_dir_sae_ckpts["img"] / cfm_args.config_name / "trainer_0"


@torch.no_grad()
def generate_fn(cap_model, images, max_new_tokens):
	device = next(cap_model.parameters()).device
	gemma = cap_model.gemma
	tokenizer = cap_model.tokenizer

	vis = cap_model.vision.get_reconstructed_clip_maps(images)[0]
	prefix_embed = cap_model.prefix(vis)
	inputs_embeds = cap_model.prepare_prefix(prefix_embed)
	B, prefix_len, _ = inputs_embeds.shape
	attention_mask = torch.ones((B, prefix_len), device=device, dtype=torch.long)

	outputs = gemma.generate(
		inputs_embeds=inputs_embeds,
		attention_mask=attention_mask,
		max_new_tokens=max_new_tokens,
		num_beams=1,
		do_sample=False,
	)
	return tokenizer.batch_decode(outputs, skip_special_tokens=False)


class GemmaPrefixCaptioner(nn.Module):
	def __init__(self, vision_encoder, gemma, prefix_adapter, tokenizer):
		super().__init__()
		self.vision = vision_encoder
		self.gemma = gemma
		self.prefix = prefix_adapter
		self.tokenizer = tokenizer

	def prepare_prefix(self, prefix_embeds):
		device = prefix_embeds.device
		B = prefix_embeds.shape[0]
		messages = [
			{"role": "user", "content": "Describe the image in detail."},
		]
		input_tokens = self.tokenizer.apply_chat_template(messages, return_tensors="pt", return_dict=True)
		input_ids = input_tokens.input_ids.to(device=device)
		inputs_embeds = self.gemma.get_input_embeddings()(input_ids)

		first_part, second_part = inputs_embeds[:, :4], inputs_embeds[:, 4:]
		return torch.cat([
			first_part.repeat(B, 1, 1), prefix_embeds,
			second_part.repeat(B, 1, 1)], dim=1)

	def forward(self, images, labels):
		device = images.device
		with torch.no_grad():
			vis = self.vision.get_reconstructed_clip_maps(images)[0]
		prefix_embeds = self.prefix(vis)

		inputs_embeds = self.prepare_prefix(prefix_embeds)
		B, prefix_len, _ = inputs_embeds.shape
		text_embeds = self.gemma.get_input_embeddings()(labels)
		inputs_embeds = torch.cat([inputs_embeds, text_embeds], dim=1)

		labels = torch.cat([
			torch.full((B, prefix_len), -100, device=device),
			labels
		], dim=1)
		attention_mask = torch.ones(
			(B, inputs_embeds.shape[1]), device=device, dtype=torch.long
		)
		return self.gemma(
			inputs_embeds=inputs_embeds,
			attention_mask=attention_mask,
			labels=labels
		)


class LlavaStyleAdapter(nn.Module):
	def __init__(self, vision_dim, lm_dim, dtype):
		super().__init__()
		self.dtype = dtype
		self.projector = nn.Sequential(
			nn.LayerNorm(vision_dim, dtype=dtype),
			nn.Linear(vision_dim, lm_dim, dtype=dtype),
			nn.GELU(),
			nn.Linear(lm_dim, lm_dim, dtype=dtype),
		)

	def forward(self, vision_feats):
		vision_feats = vision_feats.flatten(2, -1).moveaxis(-1, 1).to(dtype=self.dtype)
		return self.projector(vision_feats)


def setup_optimizers(model, args):
	opt_stage1 = torch.optim.AdamW(
		model.prefix.parameters(),
		lr=args.stage1_lr,
		weight_decay=0,
	)
	sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(
		opt_stage1, T_max=args.stage1_steps // args.accum_steps,
		eta_min=args.stage2_lr
	)
	opt_stage2 = torch.optim.AdamW(
		list(model.prefix.parameters()) +
		list(model.gemma.parameters()),
		lr=args.stage2_lr
	)
	return opt_stage1, opt_stage2, sched1


def build_model(args, dtype):
	tokenizer = AutoTokenizer.from_pretrained(args.gemma_model)
	tokenizer.pad_token = tokenizer.eos_token

	gemma = AutoModelForCausalLM.from_pretrained(
		args.gemma_model,
		torch_dtype=dtype,
		device_map="auto",
		attn_implementation=args.attn_implementation,
	)
	lm_dim = gemma.config.hidden_size
	lora_cfg = LoraConfig(
		r=16,
		lora_alpha=32,
		target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
		lora_dropout=0.05,
		bias="none",
		task_type="CAUSAL_LM"
	)
	gemma = get_peft_model(gemma, lora_cfg)

	feature_extractor, preprocess = get_img_model(SimpleNamespace(img_enc_name="dinoclip_ViT-B/16", device="cuda"))
	vision = CFM(
		feature_extractor=feature_extractor,
		autoencoder=load_dictionary(str(cfm_sae_dir()), "cuda")[0],
	)
	vision.eval()

	prefix = LlavaStyleAdapter(vision_dim=512, lm_dim=lm_dim, dtype=dtype)
	model = GemmaPrefixCaptioner(vision, gemma, prefix, tokenizer=tokenizer)
	return model, preprocess


def is_trained(key):
	return key.startswith("prefix.") or ".lora_" in key


def captioner_state_dict(model):
	"""Adapter and LoRA weights only; the Gemma base weights come from Hugging Face."""
	return {k: v for k, v in model.state_dict().items() if is_trained(k)}


def load_captioner(model, path):
	missing, unexpected = model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
	assert not unexpected, f"unexpected keys in {path}: {unexpected[:3]}"
	assert not any(is_trained(k) for k in missing), f"{path} lacks adapter or LoRA weights"


def load_trained(args):
	model, preprocess = build_model(args, dtype=torch.bfloat16)
	load_captioner(model, args.ckpt)
	model.prefix.to("cuda")
	model.eval()
	return model, preprocess


def get_args():
	p = argparse.ArgumentParser()
	p.add_argument("--exp_name", type=str)
	p.add_argument("--gemma_model", type=str)
	p.add_argument("--attn_implementation", type=str, default="sdpa", help=ATTN_HELP)
	p.add_argument("--data_dir", type=str)
	p.add_argument("--captions_db", type=str, default=None,
		help="captions index from download_dreamlip_captions_only.sh, for CC12M shards without DreamLIP captions; "
			"leave unset when the shards carry the captions (download_full_dreamlip.sh)")
	p.add_argument("--batch_size", type=int)
	p.add_argument("--stage1_lr", type=float)
	p.add_argument("--stage2_lr", type=float)
	p.add_argument("--stage1_steps", type=int)
	p.add_argument("--stage2_steps", type=int)
	p.add_argument("--accum_steps", type=int)
	p.add_argument("--out", type=str)
	return p.parse_args()
