import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector
from torch import sigmoid
import numpy as np
from copy import deepcopy
import math


class NeuralNetwork(nn.Module):
    def __init__(self, input_size, output_size):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.norm1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(0.2)

        self.fc2 = nn.Linear(128, 64)
        self.norm2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(64, output_size)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = self.fc1(x)
        x = self.norm1(x)
        x = F.leaky_relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.norm2(x)
        x = F.leaky_relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        x = torch.tanh(x)
        return x.squeeze()


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.act1 = nn.LeakyReLU(negative_slope=0.1)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='leaky_relu')
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='leaky_relu')
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.ln1(out)
        out = self.act1(out)
        out = self.fc2(out)
        out = self.ln2(out)
        out = out + identity
        out = self.act1(out)
        return out


class NeuralNetworkModular(nn.Module):
    def __init__(self, input_size, output_size):
        super(NeuralNetworkModular, self).__init__()
        self.input_layer = nn.Linear(input_size, 128)
        self.ln_input = nn.LayerNorm(128)
        self.act_input = nn.LeakyReLU(negative_slope=0.1)
        self.dropout_input = nn.Dropout(0.2)

        self.resblock1 = ResidualBlock(128)
        self.resblock2 = ResidualBlock(128)
        self.dropout_mid = nn.Dropout(0.2)

        self.output_layer = nn.Linear(128, output_size)

        nn.init.kaiming_uniform_(self.input_layer.weight, nonlinearity='leaky_relu')
        nn.init.zeros_(self.input_layer.bias)
        nn.init.kaiming_uniform_(self.output_layer.weight, nonlinearity='leaky_relu')
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = self.input_layer(x)
        x = self.ln_input(x)
        x = self.act_input(x)
        x = self.dropout_input(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.dropout_mid(x)
        logits = self.output_layer(x)
        actions = torch.tanh(logits)
        return actions.squeeze()


class TransformerNetwork(nn.Module):
    def __init__(self, robot_bounding_box, observation_per_voxel_size,
                 embedding_size, num_attention_heads=4, num_encoder_layers=1):
        super(TransformerNetwork, self).__init__()
        # transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_size, nhead=num_attention_heads,
                                                    dim_feedforward=embedding_size*4, dropout=0,
                                                   batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
        # embedding
        self.embedding = nn.Linear(observation_per_voxel_size, embedding_size)
        # positional encoding
        self.positional_encoding = self.get_positional_encoding(robot_bounding_box, embedding_size)
        # output layer
        self.output_layer = nn.Linear(embedding_size, 1)
        # save embedding size
        self.embedding_size = embedding_size

    def get_positional_encoding(self, robot_bounding_box, embedding_size):
        # positional encoding
        pe = torch.zeros(robot_bounding_box[0]*robot_bounding_box[1], embedding_size)
        position = torch.arange(0, robot_bounding_box[0]*robot_bounding_box[1], dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embedding_size, 2).float() * (-math.log(10000.0) / embedding_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        return pe.double()

    def forward(self, x):
        # linear projection
        x = self.embedding(x) * math.sqrt(self.embedding_size)
        # add positional encoding
        x = x + self.positional_encoding
        # transformer encoder
        x = self.encoder(x)
        # linear output layer
        outputs = self.output_layer(x)
        # activation
        outputs = sigmoid(outputs) - 0.4
        outputs = outputs.squeeze()
        return outputs


if __name__ == '__main__':
    mlp = NeuralNetwork(input_size=25*9, output_size=25)
    print(f'num params: {parameters_to_vector(mlp.parameters()).shape}')
    transformer = TransformerNetwork(robot_bounding_box=[5,5], observation_per_voxel_size=9, embedding_size=64,
                              num_attention_heads=8, num_encoder_layers=4)
    print(f'num params: {parameters_to_vector(transformer.parameters()).shape}')
    modular = NeuralNetworkModular(input_size=9*9, output_size=1)
    print(f'num params: {parameters_to_vector(modular.parameters()).shape}')
