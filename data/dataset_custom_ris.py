import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.utils.data as data

from bert.tokenization_bert import BertTokenizer


class CustomRISDataset(data.Dataset):
    def __init__(self,
                 args,
                 image_transforms=None,
                 target_transforms=None,
                 split='train',
                 eval_mode=False):
        self.image_transforms = image_transforms
        self.target_transform = target_transforms
        self.eval_mode = eval_mode
        self.max_tokens = 20
        self.root = Path(args.custom_data_root)
        self.split = self._resolve_split(split, args)
        self.annotation_file = self.root / f'{self.split}.json'
        if not self.annotation_file.exists():
            raise FileNotFoundError(f'Custom RIS annotation file not found: {self.annotation_file}')

        with self.annotation_file.open('r', encoding='utf-8') as f:
            self.samples = json.load(f)

        self.tokenizer = BertTokenizer.from_pretrained(args.bert_tokenizer)
        self.input_ids = []
        self.attention_masks = []

        for sample in self.samples:
            captions = sample.get('caption', [])
            sentences_for_sample = []
            attentions_for_sample = []
            for sentence_raw in captions:
                attention_mask = [0] * self.max_tokens
                padded_input_ids = [0] * self.max_tokens
                input_ids = self.tokenizer.encode(text=sentence_raw, add_special_tokens=True)
                input_ids = input_ids[:self.max_tokens]
                padded_input_ids[:len(input_ids)] = input_ids
                attention_mask[:len(input_ids)] = [1] * len(input_ids)
                sentences_for_sample.append(torch.tensor(padded_input_ids).unsqueeze(0))
                attentions_for_sample.append(torch.tensor(attention_mask).unsqueeze(0))
            self.input_ids.append(sentences_for_sample)
            self.attention_masks.append(attentions_for_sample)

    @staticmethod
    def _resolve_split(split, args):
        if split == 'train':
            return args.custom_train_split

        if split == 'test':
            return args.custom_test_split
        return split

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path = self.root / sample['image']
        mask_path = self.root / sample['mask']

        img = Image.open(image_path).convert('RGB')
        mask_array = np.array(Image.open(mask_path).convert('L'))
        mask_array = (mask_array > 0).astype(np.uint8)
        annot = Image.fromarray(mask_array, mode='P')

        if self.image_transforms is not None:
            img, target = self.image_transforms(img, annot)
        else:
            target = torch.as_tensor(mask_array.copy(), dtype=torch.int64)

        if self.eval_mode:
            embedding = []
            att = []
            for s in range(len(self.input_ids[index])):
                embedding.append(self.input_ids[index][s].unsqueeze(-1))
                att.append(self.attention_masks[index][s].unsqueeze(-1))
            tensor_embeddings = torch.cat(embedding, dim=-1)
            attention_mask = torch.cat(att, dim=-1)
        else:
            choice_sent = np.random.choice(len(self.input_ids[index]))
            tensor_embeddings = self.input_ids[index][choice_sent]
            attention_mask = self.attention_masks[index][choice_sent]

        return img, target, tensor_embeddings, attention_mask

