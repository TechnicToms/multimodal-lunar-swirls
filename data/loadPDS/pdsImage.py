import torch

import pvl
import os

import collections
import six

from .decoder import BandSequentialDecoder

from typing import Dict


class Pointer(collections.namedtuple('Pointer', ['filename', 'bytes'])):
    @staticmethod
    def _parse_bytes(value, record_bytes):
        if isinstance(value, six.integer_types):
            return (value - 1) * record_bytes

        if isinstance(value, pvl.Units) and value.units == 'BYTES':
            return value.value

        raise ValueError('Unsupported pointer type')

    @classmethod
    def parse(cls, value, record_bytes):
        """Parses the pointer label.

        Parameters
        ----------
        pointer_data
            Supported values for `pointer_data` are::

                ^PTR = nnn
                ^PTR = nnn <BYTES>
                ^PTR = "filename"
                ^PTR = ("filename")
                ^PTR = ("filename", nnn)
                ^PTR = ("filename", nnn <BYTES>)

        record_bytes
            Record multiplier value

        Returns
        -------
        Pointer object
        """
        if isinstance(value, six.string_types):
            return cls(value, 0)

        if isinstance(value, list):
            if len(value) == 1:
                return cls(value[0], 0)

            if len(value) == 2:
                return cls(value[0], cls._parse_bytes(value[1], record_bytes))

            raise ValueError('Unsupported pointer type')

        return cls(None, cls._parse_bytes(value, record_bytes))


class PDSImage:
    """PDS Data image loader class"""
    def __init__(self, root: str, imageStr: str, labelStr: str, memory_map: bool=False):
        """Loads a PDS (Planetary Data System) `.img` file and corresponding `.lbl` file. 

        Args:
            root (str): Root to both files.
            imageStr (str): Complete image file name.
            labelStr (str): Complete label file name.
            memory_map (bool): If true, memory maps the image, instead of loading it into memory. 
        """
        self.root = root
        self.imageName = imageStr
        self.labelStr = labelStr
        self.memory_map = memory_map

        self.label = self.__load_label()
        self.image = self.__loadImage()
        
    def __load_label(self) -> Dict:
        """Loads a label using the `pvl` library. 

        Returns:
            Dict: Labels.
        """
        file = os.path.join(self.root, self.labelStr)
        with open(file, 'rb') as fp:
            label = pvl.load(fp)
        return label
    
    def __loadImage(self) -> torch.Tensor:
        """Loads actual image.

        Returns:
            torch.Tensor: loaded tensor
        """
        with open(os.path.join(self.root, self.imageName), 'rb') as stream:
            img = self._decoder.decode(stream, nmap=self.memory_map)
        return img

    def __getitem__(self, indexes):
        selected_data = self.image[indexes]
        return selected_data

    @property
    def record_bytes(self):
        """Number of bytes for fixed length records."""
        return self.label.get('RECORD_BYTES', 0)
    
    @property
    def _image_pointer(self):
        return Pointer.parse(self.label['^IMAGE'], self.record_bytes)

    @property
    def _sample_type(self):
        sample_type = self.label['IMAGE']['SAMPLE_TYPE']
        try:
            return self.SAMPLE_TYPES[sample_type]
        except KeyError:
            raise ValueError('Unsupported sample type: %r' % sample_type)

    @property
    def _sample_bytes(self):
        # get bytes to match NumPy dtype expressions
        try:
            return self.data.itemsize
        except AttributeError:
            return int(self.label['IMAGE']['SAMPLE_BITS'] / 8)
    
    @property
    def shape(self):
        lines = self.label['IMAGE']['LINES']
        line_samples = self.label['IMAGE']['LINE_SAMPLES']
        bands = self.label['IMAGE']['BANDS']
        return (bands, lines, line_samples)

    @property  
    def compression(self):
        return None

    @property
    def dtype(self):
        return torch.float32

    @property
    def _decoder(self):
        storage_type = self.label['IMAGE']['BAND_STORAGE_TYPE']
        if storage_type == 'BAND_SEQUENTIAL':
            return BandSequentialDecoder(self.dtype, self.shape, self.compression)
        else:
            raise NotImplementedError(f"Storage type of {storage_type} not implemented!")

    @property
    def min_lat(self):
        return float(self.label['IMAGE_MAP_PROJECTION']['MINIMUM_LATITUDE'])
    
    @property
    def max_lat(self):
        return float(self.label['IMAGE_MAP_PROJECTION']['MAXIMUM_LATITUDE'])
    
    @property
    def westmost_lon(self):
        return float(self.label['IMAGE_MAP_PROJECTION']['WESTERNMOST_LONGITUDE'])
    
    @property
    def easternmost_lon(self):
        return float(self.label['IMAGE_MAP_PROJECTION']['EASTERNMOST_LONGITUDE'])
    
