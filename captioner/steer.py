import argparse
import torch
from PIL import Image
from cfm.cfm import CFM
from captioner_utils import ATTN_HELP, cfm_sae_dir, generate_fn, load_trained


class ConceptRemovalCFM(CFM):
	def __init__(self, feature_extractor, autoencoder, remove):
		super().__init__(feature_extractor, autoencoder)
		self.remove = remove

	def get_reconstructed_clip_maps(self, imgs):
		pooled_v = self.feature_extractor.get_pooled_feats(imgs)
		B, _, H, W = pooled_v.shape
		_, _, concept_maps = self.autoencoder.encode(pooled_v.flatten(start_dim=2).permute(0, 2, 1), return_active=True, use_threshold=False)
		concept_maps[:, :, self.remove] = 0
		clip_embeds = self.autoencoder.decode(concept_maps)
		return clip_embeds.permute(0, 2, 1).reshape(B, -1, H, W), concept_maps.permute(0, 2, 1).reshape(B, -1, H, W)


if __name__ == "__main__":
	p = argparse.ArgumentParser()
	p.add_argument("--ckpt", type=str)
	p.add_argument("--gemma_model", type=str)
	p.add_argument("--attn_implementation", type=str, default="sdpa", help=ATTN_HELP)
	p.add_argument("--image", type=str)
	p.add_argument("--remove", type=int, nargs="+")
	p.add_argument("--max_new_tokens", type=int)
	args = p.parse_args()

	model, preprocess = load_trained(args)
	model.vision = ConceptRemovalCFM(model.vision.feature_extractor, model.vision.autoencoder, remove=[]).eval()
	with open(cfm_sae_dir() / "concept_names.txt") as f:
		names = f.read().splitlines()

	images = preprocess(Image.open(args.image).convert("RGB")).cuda()[None]
	with torch.no_grad():
		acts = model.vision.get_aggregated_concept_activations(images)[0]
	active = sorted(acts.nonzero().flatten().tolist(), key=lambda i: -acts[i].item())
	print(f"{len(active)} concepts activate on {args.image} (index, name, max activation over tokens):")
	for i in active:
		print(f"{i}\t{names[i]}\t{acts[i].item():.3f}")

	print(f"\nIntervening on {len(args.remove)} concepts (index, name, max activation over tokens):")
	for i in args.remove:
		print(f"{i}\t{names[i]}\t{acts[i].item():.3f}")

	for remove, title in (([], "Caption without intervention"), (args.remove, "Caption with the concepts removed")):
		model.vision.remove = remove
		print(f"\n{title}:")
		print(generate_fn(model, images, args.max_new_tokens)[0])
