import torch
from typing import Tuple


class SonnetExponentialMovingAverage(torch.nn.Module):
    """See: https://github.com/deepmind/sonnet/blob/5cbfdc356962d9b6198d5b63f0826a80acfdf35b/sonnet/src/moving_averages.py#L25.
    They do *not* use the exponential moving average updates described in Appendix A.1 of "Neural Discrete Representation Learning".
    """
    def __init__(self, decay: float, shape: Tuple[int]):
        """Maintains an exponential moving average for a value.

        Args:
            decay (float): The decay to use. Note values close to 1 result in a slow decay whereas values close to 0 result in faster decay, tracking the input values more closely.
            shape (tuple[int]): Shape of average and hiddens
        """
        super().__init__()
        self.decay = decay
        self.counter = 0
        self.register_buffer("hidden", torch.zeros(*shape))
        self.register_buffer("average", torch.zeros(*shape))

    def update(self, value: torch.Tensor) -> None:
        """Applies EMA to the value given.

        Args:
            value (torch.Tensor): value
        """
        self.counter += 1
        with torch.no_grad():
            self.hidden -= (self.hidden - value) * (1 - self.decay)
            self.average = self.hidden / (1 - self.decay ** self.counter)

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        self.update(value)
        return self.average


class VectorQuantizer(torch.nn.Module):
    """Vector Quantizer 
    
    Ported from https://github.com/airalcorn2/vqvae-pytorch
    """
    def __init__(self, embedding_dim: int, num_embeddings: int, use_ema: bool, decay: float, epsilon: float):
        """Vector quantizer module for bottleneck layer. 

        Args:
            embedding_dim (int): Used embedding dimensionality. 
            num_embeddings (int): Number of embedding to discretize to (Vocabulary size). 
            use_ema (bool): If ema should be used.
            decay (float): Weight for the exponential moving average.
            epsilon (float): Small constant to avoid numerical instability in embedding updates.
        """
        super().__init__()
        # See Section 3 of "Neural Discrete Representation Learning" and:
        # https://github.com/deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py#L142.

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.use_ema = use_ema
        # Weight for the exponential moving average.
        self.decay = decay
        # Small constant to avoid numerical instability in embedding updates.
        self.epsilon = epsilon

        # Dictionary embeddings.
        limit = 3 ** 0.5
        e_i_ts = torch.FloatTensor(embedding_dim, num_embeddings).uniform_(
            -limit, limit
        )
        if use_ema:
            self.register_buffer("e_i_ts", e_i_ts)
        else:
            self.register_parameter("e_i_ts", torch.nn.Parameter(e_i_ts))

        # Exponential moving average of the cluster counts.
        self.N_i_ts = SonnetExponentialMovingAverage(decay, (num_embeddings,))
        # Exponential moving average of the embeddings.
        self.m_i_ts = SonnetExponentialMovingAverage(decay, e_i_ts.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat_x = x.permute(0, 2, 3, 1).reshape(-1, self.embedding_dim)
        distances = (
            (flat_x ** 2).sum(1, keepdim=True)
            - 2 * flat_x @ self.e_i_ts
            + (self.e_i_ts ** 2).sum(0, keepdim=True)
        )
        encoding_indices: torch.Tensor = distances.argmin(1)
        quantized_x = torch.nn.functional.embedding(
            encoding_indices.view(x.shape[0], *x.shape[2:]), self.e_i_ts.transpose(0, 1)
        ).permute(0, 3, 1, 2)

        # See second term of Equation (3).
        if not self.use_ema:
            dictionary_loss = ((x.detach() - quantized_x) ** 2).mean()
        else:
            dictionary_loss = None

        # See third term of Equation (3).
        commitment_loss = ((x - quantized_x.detach()) ** 2).mean()
        # Straight-through gradient. See Section 3.2.
        quantized_x = x + (quantized_x - x).detach()

        if self.use_ema and self.training:
            with torch.no_grad():
                # See Appendix A.1 of "Neural Discrete Representation Learning".

                # Cluster counts.
                encoding_one_hots = torch.nn.functional.one_hot(
                    encoding_indices, self.num_embeddings
                ).type(flat_x.dtype)
                n_i_ts: torch.Tensor = encoding_one_hots.sum(0)
                # Updated exponential moving average of the cluster counts.
                # See Equation (6).
                self.N_i_ts(n_i_ts)

                # Exponential moving average of the embeddings. See Equation (7).
                embed_sums = flat_x.transpose(0, 1) @ encoding_one_hots
                self.m_i_ts(embed_sums)

                # This is kind of weird.
                # Compare: https://github.com/deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py#L270
                # and Equation (8).
                N_i_ts_sum: torch.Tensor = self.N_i_ts.average.sum()
                N_i_ts_stable: torch.Tensor = (
                    (self.N_i_ts.average + self.epsilon)
                    / (N_i_ts_sum + self.num_embeddings * self.epsilon)
                    * N_i_ts_sum
                )
                self.e_i_ts = self.m_i_ts.average / N_i_ts_stable.unsqueeze(0)

        return (
            quantized_x,
            dictionary_loss,
            commitment_loss,
            encoding_indices.view(x.shape[0], -1),
        )

