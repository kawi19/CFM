import argparse
from PIL import Image
from captioner_utils import ATTN_HELP, generate_fn, load_trained


if __name__ == "__main__":
	p = argparse.ArgumentParser()
	p.add_argument("--ckpt", type=str)
	p.add_argument("--gemma_model", type=str)
	p.add_argument("--attn_implementation", type=str, default="sdpa", help=ATTN_HELP)
	p.add_argument("--images", type=str, nargs="+")
	p.add_argument("--max_new_tokens", type=int)
	args = p.parse_args()

	model, preprocess = load_trained(args)
	for path in args.images:
		images = preprocess(Image.open(path).convert("RGB")).cuda()[None]
		print(path)
		print(generate_fn(model, images, args.max_new_tokens)[0])
