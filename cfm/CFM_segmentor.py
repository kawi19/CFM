

import torch
from mmseg.registry import MODELS
from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.utils import resize
from cfm.cfm import CFM
from cfm.utils import get_img_model
from dictionary_learning.utils import load_dictionary
import os
import torchvision.transforms as T
from mmengine.structures import PixelData
from torch import Tensor
import torch.nn.functional as F

# --------------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------------

NORMALIZE = T.Normalize((0.485, 0.456, 0.406),
                        (0.229, 0.224, 0.225))


@MODELS.register_module()
class CFM_Segmentor(BaseSegmentor):
    """
    MMSeg-compatible wrapper around CFM (CLIP-DINOiser).
    Supports sliding-window inference.
    """

    def __init__(self,
                 name_path,
                 dataset,
                 apply_found=False,
                 method="thresholded",
                 upsampler="bilinear",
                 args=None,
                 with_bkg=False,
                 ignore_bkg=False,
                 test_cfg=None,
                 data_preprocessor=None,  
                 init_cfg=None,
                 **kwargs):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.method = method
        self.args = args
        self.dataset = dataset
        self.with_bkg = with_bkg
        self.ignore_bkg = ignore_bkg
        self.align_corners = False  # for bilinear upsampling
        self.test_cfg = test_cfg or dict(mode='whole')  # fallback to whole

        # ------------------------------------------------------------------
        # Build feature extractor
        # ------------------------------------------------------------------
        class_names, class_indices = self.get_class_names(name_path, dataset)
        self.num_classes = len(class_names)

        self.model = self.build_feature_extractor(class_names)
        decode_head = (
            self.model.clip_backbone.decode_head
            if hasattr(self.model, "clip_backbone")
            else self.model.decode_head
        )
        decode_head.use_templates = True
        decode_head.update_vocab(class_names)
        self.model.eval()  # Set to eval mode
        print("dataset:", self.dataset)
        self.up_sampler = upsampler
        if self.up_sampler == "anyup" or self.up_sampler == "anyup_logits":
            self.anyup = torch.hub.load('wimmerth/anyup', 'anyup_multi_backbone', use_natten=False) #anyup_multi_backbone
        print(f"Using upsampler {self.up_sampler}")
        supports_found = hasattr(self.model, "forward_pass")
        requested_apply_found = apply_found or (self.dataset in ["cocoobj", "voc"] and not(self.ignore_bkg))
        apply_found = requested_apply_found and supports_found
        self.model.apply_found = apply_found
        if requested_apply_found and not supports_found:
            print(
                "Apply FOUND was requested, but this feature extractor has no "
                "forward_pass method. Disabling FOUND/background refinement."
            )
        print("Apply FOUND:", self.model.apply_found)
    
        if self.method == "thresholded":
            print("Using CFM method for segmentation.")
            # ------------------------------------------------------------------
            # 🔹 LOAD AUTOENCODER 
            # ------------------------------------------------------------------
            autoencoder = self.load_autoencoder()
            autoencoder.eval()  # Set autoencoder to evaluation mode

            # ------------------------------------------------------------------
            # Build CFM model
            # ------------------------------------------------------------------
            self.cfm = CFM(
                feature_extractor=self.model,
                autoencoder=autoencoder,
                apply_found=apply_found,
                device="cuda" if torch.cuda.is_available() else "cpu"
            )


        self.vocabulary_init(name_path, dataset, self.args.device)
        self.out_channels = self.num_classes

    
    def load_autoencoder(self):
        """
        Insert your SAE loading logic here.
        """
        base_path = os.path.join(self.args.save_dir_sae_ckpts["img"], self.args.save_suffix) + self.args.config_name + "/" + 'trainer_0'
        print(f"Loading autoencoder from {base_path}")
        autoencoder, ae_config =  load_dictionary(base_path, self.args.device)
        return autoencoder


    # ------------------------------------------------------------------
    # Vocabulary utilities
    # ------------------------------------------------------------------
    def vocabulary_init(self, name_path, dataset, device):
        query_words, self.query_idx = self.get_class_names(name_path, dataset)
        self.num_queries = len(query_words)
        self.num_classes = max(self.query_idx) + 1
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)
        self.num_bkg_prompts = self.num_queries - self.num_classes + 1 if self.with_bkg and not self.ignore_bkg else 0

    def get_class_names(self, path, dataset):
        # return dataset.classes
        # self.get_class_names = dataset.METAINFO['classes']
        with open(path, 'r') as f:
            name_sets = f.readlines()
        class_names, class_indices = [], []
        for idx, names_str in enumerate(name_sets):
            names = names_str.strip().split(', ')
            class_names += names
            class_indices += [idx] * len(names)
        return class_names, class_indices

    def build_feature_extractor(self, TEXT_PROMPTS):
        print("Building feature extractor with prompts:")
        for i, prompt in enumerate(TEXT_PROMPTS):
            print(f"  Class {i}: {prompt}")
        model, preprocess = get_img_model(self.args, TEXT_PROMPTS)
        model.to(self.args.device)
        model.eval()
        return model

    # ------------------------------------------------------------------
    # MMSeg required methods
    # ------------------------------------------------------------------
    def loss(self, inputs, data_samples):
        raise NotImplementedError("Training not supported for this model.")

    def extract_feat(self, imgs):
        return self.model.feature_extractor(imgs)

    def encode_decode(self, imgs, img_metas):
        """
        Required for sliding inference.
        Returns raw logits for a batch of images (B, C, H, W)
        """
        if isinstance(imgs, list):
            imgs = torch.stack(imgs, dim=0)
        if imgs.dtype == torch.uint8:
            imgs = imgs.float() / 255.0
        if self.method == "thresholded":
            if self.up_sampler == "anyup":
                logits = self.cfm.open_vocab_segment_with_sae_fast(
                    imgs, upsampler=self.anyup)
            else: 
                logits = self.cfm.open_vocab_segment_with_sae_fast(imgs)
        elif self.method == "clip_dinoiser":
            if self.up_sampler == "anyup":
                logits = self.model.forward(imgs, upsampler=self.anyup)
            else: 
                logits = self.model.forward(imgs)
        else:
            raise ValueError(f"Unknown method: {self.method}")
        if logits.shape[-2:] != imgs.shape[-2:]:
            if self.up_sampler == "anyup_logits":
                hr_image = NORMALIZE(imgs)  # Normalize the image for AnyUp
                logits = self.anyup(hr_image, logits)
            elif self.up_sampler == "bilinear":
                logits = resize(
                    input=logits,
                    size=imgs.shape[-2:],
                    mode='bilinear',
                    align_corners=self.align_corners)
            else:
                raise ValueError(f"Unknown upsampler: {self.up_sampler}")
        return logits

    def _forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'tensor':
            return self.encode_decode(inputs, None)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        else:
            raise NotImplementedError(f"Mode {mode} not supported.")

    def predict(self, inputs, data_samples=None):
        """
        Predict segmentation maps from images.
        Handles optional upsampling and post-processing.
        """
        if isinstance(inputs, list):
            inputs = torch.stack(inputs, dim=0)
        if inputs.max() > 1.0:
            inputs = inputs.float() / 255.0

        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]
        else:
            print("No data_samples provided, using default image metadata.")
            batch_img_metas = [
                dict(
                    ori_shape=inputs.shape[2:],
                    img_shape=inputs.shape[2:],
                    pad_shape=inputs.shape[2:],
                    padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]

        logits = self.slide_inference(inputs, data_samples, batch_img_metas) if self.test_cfg.get('mode') == 'slide' else self.encode_decode(inputs, None)
        ori_shape = batch_img_metas[0]['ori_shape'][:2]

        # Resize to original dimensions
        logits = torch.nn.functional.interpolate(logits, size=ori_shape, mode='bilinear', align_corners=self.align_corners)


        return self.postprocess_result(logits, data_samples)

    def postprocess_result(self, seg_logits, data_samples):          
        batch_size = seg_logits.shape[0]
        for i in range(batch_size):
            logits_i = seg_logits[i]
            # Simple argmax. Because index 0 is 'background' for all background including datasets
            seg_pred = logits_i.argmax(0, keepdim=True)
            
            data_samples[i].set_data({
                'seg_logits': PixelData(**{'data': logits_i}),
                'pred_sem_seg': PixelData(**{'data': seg_pred})
            })

        return data_samples

    def slide_inference(self, inputs: Tensor,
                        data_samples=None, img_metas=None) -> Tensor:
        h_stride, w_stride = self.test_cfg.stride
        h_crop, w_crop = self.test_cfg.crop_size
        batch_size, _, h_img, w_img = inputs.size()
        out_channels = self.out_channels
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))
        
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)

                crop_img = inputs[:, :, y1:y2, x1:x2]
                
                crop_seg_logit = self.encode_decode(crop_img, None)
                preds += F.pad(crop_seg_logit,
                               (int(x1), int(preds.shape[3] - x2), int(y1),
                                int(preds.shape[2] - y2)))

                count_mat[:, :, y1:y2, x1:x2] += 1
                
        assert (count_mat == 0).sum() == 0
        seg_logits = preds / count_mat

        return seg_logits
