import os
import torch
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import numpy as np

from .imagenet import ImageNet, imagenet_classes, imagenet_templates

# 来自 ImageNet-A 原论文的类别子集
CLASS_SUBLIST = [
    6, 11, 13, 15, 17, 22, 23, 27, 30, 37, 39, 42, 47, 50, 57, 70, 71, 76, 79, 89, 90, 94, 96, 97, 99, 105, 107,
    108, 110, 113, 124, 125, 130, 132, 143, 144, 150, 151, 207, 234, 235, 254, 277, 283, 287, 291, 295, 298, 301,
    306, 307, 308, 309, 310, 311, 313, 314, 315, 317, 319, 323, 324, 326, 327, 330, 334, 335, 336, 347, 361, 363,
    372, 378, 386, 397, 400, 401, 402, 404, 407, 411, 416, 417, 420, 425, 428, 430, 437, 438, 445, 456, 457, 461,
    462, 470, 472, 483, 486, 488, 492, 496, 514, 516, 528, 530, 539, 542, 543, 549, 552, 557, 561, 562, 569, 572,
    573, 575, 579, 589, 606, 607, 609, 614, 626, 627, 640, 641, 642, 643, 658, 668, 677, 682, 684, 687, 701, 704,
    719, 736, 746, 749, 752, 758, 763, 765, 768, 773, 774, 776, 779, 780, 786, 792, 797, 802, 803, 804, 813, 815,
    820, 823, 831, 833, 835, 839, 845, 847, 850, 859, 862, 870, 879, 880, 888, 890, 897, 900, 907, 913, 924, 932,
    933, 934, 937, 943, 945, 947, 951, 954, 956, 957, 959, 971, 972, 980, 981, 984, 986, 987, 988
]


class ImageNetA(ImageNet):
    """Evaluation-only variant of ImageNet for ImageNet-A dataset"""
    def __init__(self, preprocess, location, batch_size=32, num_workers=8, classnames='openai'):
        super().__init__(root=location, num_shots=0, preprocess=preprocess)
        
        # 修正路径：ImageNet-A 通常在 /data/dataset/Imagenet-A
        self.dataset_dir = os.path.join(location, 'Imagenet-A', 'test')

        # 只用测试集（ImageNet-A 只有 val-like 集）
        self.test = datasets.ImageFolder(self.dataset_dir, transform=preprocess)
        
        # 替换类名和模板
        self.classnames = [imagenet_classes[i] for i in CLASS_SUBLIST]
        self.template = imagenet_templates
        self.test_loader = DataLoader(
            self.test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

    def name(self):
        return 'imagenet-a'
