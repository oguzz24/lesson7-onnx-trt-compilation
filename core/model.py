import torch
import torchvision


class Resnet18(torch.nn.Module):
    def __init__(self, num_classes=1000, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = torchvision.models.resnet18(weights=weights)
        self.resnet.fc = torch.nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)


def load_resnet18(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = Resnet18(state['resnet.fc.weight'].shape[0], pretrained=False)
    model.load_state_dict(state)
    return model.eval()
