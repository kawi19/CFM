import argparse
from img2dataset import download
from download_dreamlip_captions_only import download_csv


def download_images(csv, out, processes, threads):
	download(
		url_list=csv,
		input_format="csv",
		url_col="Image Path",
		save_additional_columns=["longIB_captions", "longSV_captions", "longLLA_captions"],
		output_folder=out,
		output_format="webdataset",
		image_size=512,
		resize_mode="keep_ratio",
		resize_only_if_bigger=True,
		processes_count=processes,
		thread_count=threads,
	)


if __name__ == "__main__":
	p = argparse.ArgumentParser()
	p.add_argument("--out", type=str)
	p.add_argument("--processes", type=int)
	p.add_argument("--threads", type=int)
	args = p.parse_args()

	download_images(download_csv(args.out), args.out, args.processes, args.threads)
