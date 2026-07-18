import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class BaseDualStream(nn.Module):
    def __init__(self, long_net, short_net):
        super().__init__()
        self.long_net = long_net
        self.short_net = short_net

    def forward_long(self, x_L, center_id=None):
        return self.long_net(x_L)

    def forward_short(self, x_S):
        return self.short_net(x_S)


class Standard_UNet_Dual(BaseDualStream):
    def __init__(self):
        long_net = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=1)
        short_net = smp.Unet(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=3)
        super().__init__(long_net, short_net)

class UNetPlusPlus_Dual(BaseDualStream):
    def __init__(self):
        long_net = smp.UnetPlusPlus(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=1)
        short_net = smp.UnetPlusPlus(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=3)
        super().__init__(long_net, short_net)

class Attention_UNet_Dual(BaseDualStream):
    def __init__(self):
        long_net = smp.MAnet(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=1)
        short_net = smp.MAnet(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=3)
        super().__init__(long_net, short_net)


class nnUNet_2D_Core_Dual(BaseDualStream):
    def __init__(self):
        long_net = smp.Unet(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=1)
        short_net = smp.Unet(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=3)
        super().__init__(long_net, short_net)


class TransUNet_Lite_Dual(BaseDualStream):
    def __init__(self):
        long_net = smp.Segformer(encoder_name='mit_b0', encoder_weights='imagenet', in_channels=3, classes=1)
        short_net = smp.Segformer(encoder_name='mit_b0', encoder_weights='imagenet', in_channels=3, classes=3)
        super().__init__(long_net, short_net)

class SwinUNet_Core_Dual(BaseDualStream):
    def __init__(self):
        long_net = smp.Segformer(encoder_name='mit_b2', encoder_weights='imagenet', in_channels=3, classes=1)
        short_net = smp.Segformer(encoder_name='mit_b2', encoder_weights='imagenet', in_channels=3, classes=3)
        super().__init__(long_net, short_net)


def get_sota_model(model_name):
    models = {
        'unet': Standard_UNet_Dual,
        'unet++': UNetPlusPlus_Dual,
        'attention_unet': Attention_UNet_Dual,
        'nnunet_proxy': nnUNet_2D_Core_Dual,
        'transunet': TransUNet_Lite_Dual,
        'swinunet': SwinUNet_Core_Dual
    }
    if model_name.lower() not in models:
        raise ValueError(f"Unsupported model: {model_name}. List: {list(models.keys())}")
    
    return models[model_name.lower()]()