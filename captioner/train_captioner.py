import json
import os
import random
import sqlite3
import webdataset as wds
import wandb
import torch
from captioner_utils import build_model, setup_optimizers, captioner_state_dict, get_args


class CustomDataCollatorImg:
	def __call__(self, batch):
		return torch.cat([s["image"] for s in batch], dim=0), [s["txt"] for s in batch]


class DreamLIPCaptionTransform:
	def __init__(self, image_transform, captions_db):
		self.image_transform = image_transform
		self.captions_db = captions_db
		self.db = None
		self.keys = [
			"longIB_captions",
			"longSV_captions",
			"longLLA_captions",
		]

	def captions(self, sample):
		if self.captions_db is None:
			return sample["json"]
		if self.db is None:
			self.db = sqlite3.connect(f"file:{self.captions_db}?mode=ro", uri=True)
		row = self.db.execute("SELECT captions FROM captions WHERE url = ?", (sample["json"]["url"],)).fetchone()
		return None if row is None else json.loads(row[0])

	def __call__(self, sample):
		captions = self.captions(sample)
		if captions is None:
			return None
		return {
			"image": self.image_transform(sample["image"])[None],
			"txt": captions[random.choice(self.keys)],
		}


def get_dreamlip_wds_dataset(input_shards, transform, captions_db):
	caption_transform = DreamLIPCaptionTransform(image_transform=transform, captions_db=captions_db)

	def has_image_and_json(sample):
		return "image" in sample and "json" in sample

	pipeline = [
		wds.SimpleShardList(input_shards),
		wds.split_by_worker,
		wds.tarfile_to_samples(),
		wds.decode("pilrgb", handler=wds.ignore_and_continue),
		wds.rename(image="jpg;png;jpeg;webp", json="json"),
		wds.select(has_image_and_json),
		wds.map(caption_transform),
	]
	return wds.DataPipeline(*pipeline)


def get_dataloader(dataset, batch_size, num_workers):
	return torch.utils.data.DataLoader(
		dataset,
		batch_size=batch_size,
		shuffle=False,
		num_workers=num_workers,
		pin_memory=True,
		collate_fn=CustomDataCollatorImg(),
		prefetch_factor=3,
	)


def save_checkpoint(model, out, step, previous):
	path = f"{out}/ckpt_{step}.pt"
	torch.save(captioner_state_dict(model), path)
	if previous is not None:
		os.remove(previous)
	return path


def train(args):
	wandb.init(
		project="Captioning", name=args.exp_name,
		config=vars(args),
	)
	device = "cuda"; dtype = torch.bfloat16
	model, image_preprocessor = build_model(args, dtype=dtype)
	model.prefix.to(device)
	model.tokenizer.padding_side = 'right'
	opt1, opt2, sched1 = setup_optimizers(model, args)

	tar_files = [os.path.join(args.data_dir, path) for path in os.listdir(args.data_dir) if path.endswith(".tar")]
	dataset = get_dreamlip_wds_dataset(tar_files, transform=image_preprocessor, captions_db=args.captions_db)
	train_dataloader = get_dataloader(dataset, batch_size=args.batch_size, num_workers=10)

	max_grad_norm = 1.0
	step = 1
	last_ckpt = None
	while True:
		for images, captions in train_dataloader:
			label_ids = model.tokenizer(
				captions,
				padding=True,
				truncation=True,
				max_length=340,
				add_special_tokens=True,
				return_tensors="pt"
			).input_ids
			label_ids = label_ids[:, 1:]

			if step <= args.stage1_steps:
				model.gemma.eval()
				opt = opt1; sched = sched1
			elif step <= (args.stage1_steps + args.stage2_steps):
				model.gemma.train()
				opt = opt2; sched = None
			else:
				print(f"Finished training at step {step}")
				return
			with torch.autocast(dtype=torch.bfloat16, device_type='cuda'):
				out = model(
					images=images.to(device),
					labels=label_ids.to(device)
				)
				loss = out.loss
			loss.backward()
			if step % args.accum_steps == 0:
				torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], max_grad_norm)
				opt.step()
				model.zero_grad()
				if sched is not None:
					sched.step()

			if step % (3_000 * args.accum_steps) == 0:
				print(f"step {step} | loss {loss.item():.4f}")
				last_ckpt = save_checkpoint(model, args.out, step, last_ckpt)

			wandb.log(dict(loss=loss.item(), lr=sched1.get_last_lr()[0]), step=step, commit=True)
			step += 1


if __name__ == '__main__':
	args = get_args()
	train(args)
