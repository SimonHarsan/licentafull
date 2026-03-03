import torch
import torch.nn as nn

class NeuralNet(nn.Module):
    def __init__(self, input_size: int, num_classes: int, hidden_units=(128, 64), dropout=0.3):
        super(NeuralNet, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden_units[0])
        self.bn1 = nn.BatchNorm1d(hidden_units[0])
        self.act1 = nn.ReLU()
        self.do1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_units[0], hidden_units[1])
        self.bn2 = nn.BatchNorm1d(hidden_units[1])
        self.act2 = nn.ReLU()
        self.do2 = nn.Dropout(dropout)

        self.out = nn.Linear(hidden_units[1], num_classes)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.do1(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.act2(x)
        x = self.do2(x)

        x = self.out(x)
        return x