"""The dense network used by the GeoVel analysis forms."""

try:
    from torch import nn
except ImportError:
    nn = None


class DenseModel(nn.Module if nn is not None else object):
    def __init__(self, input_dim, output_dim, hidden_units, dropout_rate, activation_fn):
        super().__init__()

        layers = []
        current_input_dim = input_dim

        # Словарь функций активации для простоты использования
        activation_dict = {
            'relu': nn.ReLU(),
            'sigmoid': nn.Sigmoid(),
            'tanh': nn.Tanh(),
            'leaky_relu': nn.LeakyReLU()
        }

        if activation_fn not in activation_dict:
            raise ValueError(f"Unsupported activation function: {activation_fn}")

        activation_layer = activation_dict[activation_fn]

        for units in hidden_units:
            layers.append(nn.Linear(current_input_dim, units))
            layers.append(activation_layer)
            layers.append(nn.Dropout(dropout_rate))
            current_input_dim = units

        layers.append(nn.Linear(current_input_dim, output_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = x.float()
        return self.model(x).squeeze(1).float()
