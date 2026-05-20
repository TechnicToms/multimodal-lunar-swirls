import torch
from typing import IO, Tuple, Type
import mmap


class BandSequentialDecoder(object):
    def __init__(self, dtype: Type, shape: Tuple, compression=None):
        """Sequential band decoder object. Uses stream to convert it into a tensor object.

        Args:
            dtype (Type): The type of the expected data.
            shape (Tuple): Shape of data as tuple
            compression (optional): Used compression. Defaults to None.
        """
        self.dtype = dtype
        self.shape = shape
        self.sample_bytes = dtype.itemsize
        self.compression = compression

    @property
    def size(self):
        return torch.prod(torch.tensor(self.shape))

    def decode(self, stream: IO[bytes], nmap: bool=False) -> torch.Tensor:
        """Decodes a given stream using pytorch. 

        Args:
            stream (IO[bytes]): Input stream.
            nmap (bool, optional): If true memory maps the image. Defaults to False.

        Returns:
            torch.Tensor: Decoded stream.
        """
        if nmap:
            # TODO: Not sure if this works properly 
            data = mmap.mmap(stream.fileno(), self.size * self.sample_bytes, access=mmap.ACCESS_READ)
            image_data = data[0: self.size * self.sample_bytes]
            data.close()
            image_tensor = torch.frombuffer(image_data, dtype=self.dtype)
            return image_tensor.reshape(self.shape)

        data = torch.frombuffer(stream.read(self.size * self.sample_bytes), dtype=self.dtype)
        return data.reshape(self.shape)
