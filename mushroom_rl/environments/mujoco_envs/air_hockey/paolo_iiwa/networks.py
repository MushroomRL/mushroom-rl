from functools import partial

import torch
import torch.nn as nn

ActivationLayer = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'selu': nn.SELU}  # selu: Paolo's KUKA config


def build_mlp(input_dim, n_features, output_dim, activation):
    layers = [nn.Linear(input_dim, n_features[0]), ActivationLayer[activation]()]
    for i in range(1, len(n_features)):
        layers += [nn.Linear(n_features[i - 1], n_features[i]), ActivationLayer[activation]()]
    layers.append(nn.Linear(n_features[-1], output_dim))
    return nn.Sequential(*layers)


def weight_init(m, activation):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain(activation))


class SACCriticNetwork(nn.Module):
    def __init__(self, input_shape, output_shape, n_features, activation='relu', **kwargs):
        super().__init__()
        self.trunk = build_mlp(input_shape[-1], n_features, output_shape[0], activation)
        self.apply(partial(weight_init, activation=activation))

    def forward(self, state, action):
        state_action = torch.cat((state.float(), action.float()), dim=1)
        return self.trunk(state_action).squeeze()


class SACActorNetwork(nn.Module):
    def __init__(self, input_shape, output_shape, n_features, activation='relu', **kwargs):
        super().__init__()
        self.trunk = build_mlp(input_shape[-1], n_features, output_shape[0], activation)

    def forward(self, state):
        return self.trunk(torch.squeeze(state, 1).float())
