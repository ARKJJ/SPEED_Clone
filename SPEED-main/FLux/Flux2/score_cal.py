import os
import re
import argparse
import traceback
import torch
import torch_fidelity
import pandas as pd

from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer


def _as_feature_tensor(output):
    if torch.is_tensor(output):
        return output
    if hasattr(output, 'pooler_output') and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, 'last_hidden_state') and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError(f"Cannot extract feature tensor from {type(output).__name__}")


def _safe_coco_prompt_filename(prompt, max_len=140):
    stem = re.sub(r"[^\w\s]", "", str(prompt), flags=re.UNICODE).replace(" ", "_")
    stem = re.sub(r"_+", "_", stem).strip("_")
    return f"{(stem or 'prompt')[:max_len]}.png"


class Generate_Dataset(Dataset):
    def __init__(self, path, content, sub_root, coco_flat=False, coco_prompt_filenames=False):
        super().__init__()
        content_sub_root = "" if content == 'coco' and coco_flat else sub_root
        root_path = os.path.join(path, content, content_sub_root)
        self.content = content
        self.images = [os.path.join(root_path, name) for name in os.listdir(root_path)]
        if content == 'coco':
            df = pd.read_csv("data/mscoco.csv")
            if coco_prompt_filenames:
                prompts = {
                    _safe_coco_prompt_filename(prompt): str(prompt)
                    for prompt in df['text']
                }
                self.texts = [prompts[os.path.basename(x)] for x in self.images]
            else:
                self.texts = [df.loc[df['image_id'].isin([int(os.path.basename(x).replace('COCO_val2014_', '').split('.')[0])]), 'text'].tolist()[0] for x in self.images]
        else:
            self.texts = [('_').join(os.path.splitext(os.path.basename(x))[0].split('_')[:-1]) for x in self.images]

    def __len__(self,):
        return len(self.images)

    def __getitem__(self, idx):
        return {'text': self.texts[idx], 'image': self.images[idx], 'content': self.content}


class CLIP_Score():
    def __init__(self, version='openai/clip-vit-large-patch14', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = CLIPModel.from_pretrained(version)
        self.processor = CLIPProcessor.from_pretrained(version)
        self.tokenizer = CLIPTokenizer.from_pretrained(version)
        self.device = device
        self.model = self.model.to(self.device)

    def __call__(self, dataloader):
        out_score = 0
        for item in dataloader:
            out_score_matrix = self.model_output(images=item['image'], texts=item['text'])
            out_score += out_score_matrix.mean().item()
        return out_score / len(dataloader)

    def model_output(self, images, texts):
        torch.cuda.empty_cache()
        images_feats = self.processor(images=[Image.open(img) for img in images], return_tensors="pt").to(self.device)
        images_feats = self.model.get_image_features(**images_feats)
        images_feats = _as_feature_tensor(images_feats)

        texts_feats = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt",).to(self.device)
        texts_feats = self.model.get_text_features(**texts_feats)
        texts_feats = _as_feature_tensor(texts_feats)

        images_feats = images_feats / images_feats.norm(dim=1, p=2, keepdim=True)
        texts_feats = texts_feats / texts_feats.norm(dim=1, p=2, keepdim=True)
        score = (images_feats * texts_feats).sum(-1)
        return score


def find_root_paths(root_dir, sub_root):
    return sorted(
        list({os.path.abspath(os.path.join(dirpath, '..'))
                for dirpath, dirnames, _ in os.walk(root_dir) if sub_root in dirnames})
    )


def has_baseline_record(txt_content, content):
    return any(
        line.startswith(content + ':') and 'Baseline CS' in line and 'FID is' in line
        for line in txt_content.splitlines()
    )


def baseline_image_dir(root_path, pretrained_path, content):
    if content == 'coco':
        return "data/pretrain/coco/coco/original"
    pretrained_candidate = os.path.join(pretrained_path, content, 'original')
    if os.path.isdir(pretrained_candidate):
        return pretrained_candidate
    local_candidate = os.path.join(root_path, content, 'original')
    if os.path.isdir(local_candidate):
        return local_candidate
    raise FileNotFoundError(
        f"Missing baseline images for '{content}'. Checked {pretrained_candidate} and {local_candidate}"
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--contents', type=str)
    parser.add_argument('--root_path', type=str)
    parser.add_argument('--sub_root', type=str, default='edit')
    parser.add_argument('--pretrained_path', type=str)
    parser.add_argument('--coco_flat', action='store_true')
    parser.add_argument('--coco_prompt_filenames', action='store_true')
    args = parser.parse_args()

    contents = [item.strip() for item in args.contents.split(',')]
    root_paths = find_root_paths(args.root_path, args.sub_root)
    if args.coco_flat and 'coco' in contents and os.path.isdir(os.path.join(args.root_path, 'coco')):
        root_paths = sorted(set(root_paths + [os.path.abspath(args.root_path)]))
    if not root_paths:
        raise RuntimeError(f"No '{args.sub_root}' directories found under {args.root_path}")

    CS_calculator = CLIP_Score()

    for root_path in root_paths:
        try:
            save_txt = os.path.join(root_path, 'record_metrics.txt')
            if not os.path.exists(save_txt):
                with open(save_txt, 'a') as f:
                    f.writelines('*************************** \n')
                    f.writelines(f'Calculating the metrics for {root_path} \n')

            with open(save_txt, 'r') as f:
                txt_content = f.read()
            for content in tqdm(contents):
                if has_baseline_record(txt_content, content):
                    continue
                dataset = Generate_Dataset(
                    root_path,
                    content,
                    args.sub_root,
                    coco_flat=args.coco_flat,
                    coco_prompt_filenames=args.coco_prompt_filenames,
                )
                dataloader = DataLoader(dataset, batch_size=10)
                CS = CS_calculator(dataloader)
                baseline_dir = baseline_image_dir(root_path, args.pretrained_path, content)
                baseline_root = os.path.dirname(os.path.dirname(baseline_dir))
                baseline_dataset = Generate_Dataset(baseline_root, content, 'original')
                baseline_dataloader = DataLoader(baseline_dataset, batch_size=10)
                baseline_CS = CS_calculator(baseline_dataloader)
                edit_sub_root = "" if content == 'coco' and args.coco_flat else args.sub_root
                FIDELITY = torch_fidelity.calculate_metrics(
                    input1=os.path.join(root_path, content, edit_sub_root),
                    input2=baseline_dir,
                    cuda=True,
                    fid=True,
                    verbose=False,
                )
                with open(save_txt, 'a') as f:
                    f.writelines(
                        f"{content}: Edit CS is {CS * 100}, "
                        f"Baseline CS is {baseline_CS * 100}, "
                        f"FID is {FIDELITY['frechet_inception_distance']} \n"
                    )
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Failed to calculate metrics for {root_path}") from e
