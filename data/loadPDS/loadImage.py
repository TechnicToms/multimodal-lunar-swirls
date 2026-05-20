import torch
import torchvision
import torchvision.transforms

import os

from data.loadPDS.pdsImage import PDSImage
from data.loadMAT.loadmat import load_cube, load_element_abundances, load_wac

from helpers.terminalColor import terminalColor as tc


if __name__ == "__main__":
    import matplotlib.pyplot as plt 

    path = "/Users/tsa/Documents - planck/data/swirl/miniRF/s1"
    imageFile = "lsz_06602_2s1_eku_14s017_v1.img"
    labelFile = "lsz_06602_2s1_eku_14s017_v1.lbl"

    # Load raw images
    pds_img = PDSImage(root=path, imageStr=imageFile, labelStr=labelFile, memory_map=True)
    wac = load_wac(path="/Users/tsa/Documents - planck/data/swirl/m3/swirl_06602_normalisation")


    val = pds_img[0, 100:1834, :]
    val[val>100] = 0.0
    val[val<-100] = 0.0
    scale_transform = torchvision.transforms.Resize(254, interpolation=torchvision.transforms.InterpolationMode.BICUBIC)
    down_scaled = scale_transform(val[None, None, ...])[0,0, ...]


    plt.subplot(1, 2, 1)
    plt.imshow(wac[14:268, :])
    plt.subplot(1, 2, 2)
    plt.imshow(down_scaled)
    plt.show()

    # plt.imsave("down_scaled.png", down_scaled)
    # plt.imsave("wac.png", wac[14:268, :])

    print(tc.success + "finished!")