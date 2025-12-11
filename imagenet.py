import os
import math
import random
from collections import defaultdict

import torch
import torchvision
import torchvision.transforms as transforms

import torchvision.datasets as datasets


imagenet_classes = ["fake", "real"]
imagenet_templates = ["an image of a {} face."]

class ImageNet():

    dataset_dir = 'imagenet'

    def __init__(self, root, num_shots, preprocess, train_preprocess=None, test_preprocess=None):

        self.dataset_dir = os.path.join(root, self.dataset_dir)
        self.image_dir = os.path.join(self.dataset_dir, 'images')
        
        if train_preprocess is None:
            train_preprocess = transforms.Compose([
                                                    transforms.RandomResizedCrop(size=224, scale=(0.08, 1), interpolation=transforms.InterpolationMode.BICUBIC),
                                                    transforms.RandomHorizontalFlip(p=0.5),
                                                    transforms.ToTensor(),
                                                    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
                                                ])
        
        if test_preprocess is None:
            test_preprocess = preprocess
        
        self.train_x = datasets.ImageFolder(os.path.join(os.path.join(self.dataset_dir, 'train')), transform=train_preprocess)
        self.val = datasets.ImageFolder(os.path.join(os.path.join(self.dataset_dir, 'train')), transform=preprocess)
        self.test = datasets.ImageFolder(os.path.join(os.path.join(self.dataset_dir, 'val')), transform=test_preprocess)
        
        #num_shots_val = min(4, num_shots)
        num_shots_val = 1
        
        self.template = imagenet_templates
        self.classnames = imagenet_classes

        split_by_label_dict = defaultdict(list)
        for i in range(len(self.train_x.imgs)):
            split_by_label_dict[self.train_x.targets[i]].append(self.train_x.imgs[i])
        imgs = []
        targets = []
        imgs_val = []
        targets_val = []
        for label, items in split_by_label_dict.items():
            samples = random.sample(items, num_shots + num_shots_val)
            imgs = imgs + samples[0:num_shots]
            imgs_val = imgs_val + samples[num_shots:num_shots+num_shots_val]
            targets = targets + [label for i in range(num_shots)]
            targets_val = targets_val + [label for i in range(num_shots_val)]
            
        self.train_x.imgs = imgs
        self.train_x.targets = targets
        self.train_x.samples = imgs
        
        self.val.imgs = imgs_val
        self.val.targets = targets_val
        self.val.samples = imgs_val