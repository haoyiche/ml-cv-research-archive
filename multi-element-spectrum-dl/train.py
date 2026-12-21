from utils import read_split_data, Config, CacheDataSet, GetLogging
from engine import evaluate, train_one_epoch
import torch
import torch.optim as optim
from torchvision import transforms
from models import ViT
from torch.optim import lr_scheduler
import math
import pandas as pd
import numpy as np

if __name__ == '__main__':
    configer = Config()

    train_transform = transforms.Compose([transforms.ToTensor(),
                                          # transforms.Normalize([0.485], [0.229])
                                          ])

    val_transform = transforms.Compose([transforms.ToTensor(),
                                        # transforms.Normalize([0.485], [0.229])
                                        ])

    for dataset_name, (dataset_path, num_classes) in configer.datasets.items():
        logger = GetLogging.get_logger(dataset_name)

        train_data, test_data, train_label, test_label = read_split_data(dataset_path, 0.1)

        train_dataset = CacheDataSet(images_path=train_data,
                                  images_class=train_label,
                                  transform=train_transform)

        val_dataset = CacheDataSet(images_path=test_data,
                                images_class=test_label,
                                transform=val_transform)

        train_loader = torch.utils.data.DataLoader(train_dataset,
                                                   batch_size=configer.batch_size,
                                                   shuffle=True,
                                                   pin_memory=True,
                                                   num_workers=configer.num_work,
                                                   collate_fn=train_dataset.collate_fn)

        val_loader = torch.utils.data.DataLoader(val_dataset,
                                                 batch_size=configer.batch_size,
                                                 shuffle=False,
                                                 pin_memory=True,
                                                 num_workers=configer.num_work,
                                                 collate_fn=val_dataset.collate_fn)

        model = ViT(image_size=(1, 1024),patch_size=(1, 32),num_classes=num_classes,dim=64,depth=6,heads=4,
                    mlp_dim=128,dropout=0.1,emb_dropout=0.1, channels=1).to(configer.device)
        model_name = 'ViT'
        # checkpoint = torch.load('checkpoint/pre_efficientnetv2-m.pth')
        # state_dict = {}
        # for k, v in checkpoint.items():
        #     if model.state_dict()[k].numel() == v.numel():
        #         state_dict[k] = v
        # msg = model.load_state_dict(state_dict, strict=False)

        optimizer = optim.Adam(model.parameters(), lr=configer.lr, weight_decay=1E-4)

        lf = lambda x: ((1 + math.cos(x * math.pi / configer.epoch)) / 2) * (1 - configer.lrf) + configer.lrf  # cosine
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

        best_acc = 0.

        train_loss_lst, train_acc_lst, val_loss_lst, val_acc_lst = [], [], [], []
        train_orr_lst, train_far_lst, train_frr_lst = [], [], []
        test_orr_lst, test_far_lst, test_frr_lst = [], [], []

        for epoch in range(configer.epoch):
            # train
            train_loss, train_acc = train_one_epoch(model=model,
                                                    optimizer=optimizer,
                                                    data_loader=train_loader,
                                                    device=configer.device,
                                                    epoch=epoch)

            scheduler.step()

            # validate
            val_loss, val_acc = evaluate(model=model,
                                         data_loader=val_loader,
                                         device=configer.device,
                                         epoch=epoch)

            logger.info(f"Data: {dataset_name}, Epoch: {epoch}, train acc: {train_acc},"
                        f" test loss: {val_loss}, test acc: {val_acc}")

            train_loss_lst.append(train_loss)
            train_acc_lst.append(train_acc)
            val_loss_lst.append(val_loss)
            val_acc_lst.append(val_acc)

            if best_acc < val_acc:
                torch.save(model.state_dict(), "weights/{}_{}_best_model.pth".format(dataset_name, model_name))
                best_acc = val_acc
        
        train_loss_lst.append(max(train_loss_lst))
        train_acc_lst.append(max(train_acc_lst))
        val_loss_lst.append(max(val_loss_lst))
        val_acc_lst.append(max(val_acc_lst))
        
        train_loss_lst = np.array(train_loss_lst).reshape(-1, 1)
        train_acc_lst = np.array(train_acc_lst).reshape(-1, 1)
        val_loss_lst = np.array(val_loss_lst).reshape(-1, 1)
        val_acc_lst = np.array(val_acc_lst).reshape(-1, 1)

        saveData = np.concatenate([train_loss_lst, train_acc_lst, val_loss_lst, val_acc_lst], axis=1)
        col = ['train_loss', 'train_accuracy', 'val_loss', 'val_accuracy']
        saveData_frame = pd.DataFrame(saveData, columns=col)
        saveData_frame.to_csv('results1/{}_{}.csv'.format(dataset_name, model_name))

