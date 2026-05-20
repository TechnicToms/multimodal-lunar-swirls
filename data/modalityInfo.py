import hashlib


def generate_uint15_hash(seed_str: str) -> int:
    """Generates a hash of the seed string as an unsigned int15 integer

    Args:
        seed_str (str): Seed to use

    Returns:
        int: Hashed string as integer
    """
    return int(hashlib.sha256(seed_str.encode('utf-8')).hexdigest(), 16) % (2**15)

ALL_DATA_IDS_RAINER_GAMMA = ['01461', '01806', '01806_2', '01807', '03026', '03027', '03028', '03029', '03373']
ALL_DATA_IDS_SWIRL = ['02082', '02608', '02609', '03648', '06602', '06603']
ALL_DATA_IDS_SWIRL_AIRY = ['02094', '02619', '02620', '06613', '06614', '06615', '06616']
ALL_DATA_IDS_SWIRL_MOSCOVIENSE = ['02305', '02307', '02308', '02833', '05786', '06129', '06824']
ALL_DATA_IDS_SWIRL_MARE_INGENII = ['01591', '02289', '02290', '02465', '02818', '03161', '03162', '03163', '03164', '04547', '04728']
ALL_DATA_IDS_SWIRL_GODDARD_C = ['01671', '06538']
ALL_DATA_IDS_SWIRL_GERASIMOVICH = ['02396', '02741', '02742', '02743']
ALL_DATA_IDS_SWIRL_RUMFOLD_T = ['02263', '02266', '03137', '03138', '04521', '04702', '04704']
ALL_DATA_IDS = ALL_DATA_IDS_RAINER_GAMMA + ALL_DATA_IDS_SWIRL + ALL_DATA_IDS_SWIRL_AIRY + ALL_DATA_IDS_SWIRL_MOSCOVIENSE + ALL_DATA_IDS_SWIRL_MARE_INGENII + ALL_DATA_IDS_SWIRL_GODDARD_C + ALL_DATA_IDS_SWIRL_GERASIMOVICH + ALL_DATA_IDS_SWIRL_RUMFOLD_T

MODALITY_INFO = {
    #############################
    #   M3 related data info    #
    #############################
    "wac": {
        "id": generate_uint15_hash('wac'),
        "abbreviation": "wac",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 2048,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    # "cube": {
    #     "id": generate_uint15_hash('cube'),
    #     "abbreviation": "cube",
    #     "img_size": 128,
    #     "in_channels": 84,
    #     "type": "img",
    #     # Tokenizer parameters
    #     "patchSize": 8,                 # Used patch size
    #     "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
    #     "vocabSize": 9128,              # Dictionary size of tokenizer
    #     "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
    #     # Masking
    #     "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
    #     "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
    #     "max_tokens": 256,              # Maximum number of tokens possible
    #     "min_tokens": 32                # Minimum number of tokens needed
    # },
    ###########################
    #   Elemental abundance   #
    ###########################
    "titan": {
        "id": generate_uint15_hash('titan'),
        "abbreviation": "ti",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "calcium": {
        "id": generate_uint15_hash('calcium'),
        "abbreviation": "ca",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "aluminum": {
        "id": generate_uint15_hash('aluminum'),
        "abbreviation": "al",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "iron": {
        "id": generate_uint15_hash('iron'),
        "abbreviation": "fe",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "magnesium": {
        "id": generate_uint15_hash('magnesium'),
        "abbreviation": "mg",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "oxygen": {
        "id": generate_uint15_hash('oxygen'),
        "abbreviation": "o",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "silicium": {
        "id": generate_uint15_hash('silicium'),
        "abbreviation": "si",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    #############################
    #   Brightness temperature  #
    #############################
    "brightness_temperature": {
        "id": generate_uint15_hash('brightness_temperature'),
        "abbreviation": "bt",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1536,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    ##########################
    #   Geometry (DEM...)    # 
    ##########################
    "dem": {
        "id": generate_uint15_hash('dem'),
        "abbreviation": "dem",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 2048,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "albedo": {
        "id": generate_uint15_hash('albedo'),
        "abbreviation": "aldo",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    ############################
    #   Spectral Parameters    #
    ############################
    "lmin1": {
        "id": generate_uint15_hash('lmin1'),
        "abbreviation": "lmin1",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "bd1": {
        "id": generate_uint15_hash('bd1'),
        "abbreviation": "bd1",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "fwhm1": {
        "id": generate_uint15_hash('fwhm1'),
        "abbreviation": "fwhm1",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "csl1": {
        "id": generate_uint15_hash('csl1'),
        "abbreviation": "csl1",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "ibd1": {
        "id": generate_uint15_hash('ibd1'),
        "abbreviation": "ibd1",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "lmin2": {
        "id": generate_uint15_hash('lmin2'),
        "abbreviation": "lmin2",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "bd2": {
        "id": generate_uint15_hash('bd2'),
        "abbreviation": "bd2",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "fwhm2": {
        "id": generate_uint15_hash('fwhm2'),
        "abbreviation": "fwhm2",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "csl2": {
        "id": generate_uint15_hash('csl2'),
        "abbreviation": "csl2",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "ibd2": {
        "id": generate_uint15_hash('ibd2'),
        "abbreviation": "ibd2",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    #########################
    #   mineral abundance   #
    #########################
    "pyroxene": {
        "id": generate_uint15_hash('pyroxene'),
        "abbreviation": "px",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "plagioclase": {
        "id": generate_uint15_hash('plagioclase'),
        "abbreviation": "pi",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "olivine": {
        "id": generate_uint15_hash('olivine'),
        "abbreviation": "ol",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "ilmenite": {
        "id": generate_uint15_hash('ilmenite'),
        "abbreviation": "ilm",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "orthopyroxene": {
        "id": generate_uint15_hash('orthopyroxene'),
        "abbreviation": "opx",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "pigeonite": {
        "id": generate_uint15_hash('pigeonite'),
        "abbreviation": "pgt",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "agglutinates": {
        "id": generate_uint15_hash('agglutinates'),
        "abbreviation": "agg",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    #################################
    #   miniRF related data info    #
    #################################
    "stokes": {
        "id": generate_uint15_hash('stokes'),
        "abbreviation": "stok",
        "img_size": 128,
        "in_channels": 4,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1024,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "sc-pol": {
        "id": generate_uint15_hash('sc-pol'),
        "abbreviation": "scp",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1536,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "op-pol": {
        "id": generate_uint15_hash('op-pol'),
        "abbreviation": "opp",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1536,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "cp-pol": {
        "id": generate_uint15_hash('cp-pol'),
        "abbreviation": "cpp",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1536,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    "degree-pol": {
        "id": generate_uint15_hash('degree-pol'),
        "abbreviation": "m",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": 1536,              # Dictionary size of tokenizer
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
    ##########################
    #   Textual data info    #
    ##########################
    "pos": {
        "id": generate_uint15_hash('pos'),
        "abbreviation": "pos",
        "img_size": None,
        "in_channels": None,
        "type": "text",
        # Tokenizer parameters
        "vocabSize": 64,               # Dictionary size of tokenizer
        "eos_id": 2,                 # End of sequence token id
        "vocab_pos_offset": 25,        # Offset to be added to the positional tokenizer target ids
        "embed_dim": 64,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [0.1, 0.4],    # Dirichlet concentration parameter for input
        "target_alphas": [0.1, 0.4],   # Dirichlet concentration parameter for target
        "max_tokens": 64,               # Maximum number of tokens possible
        "min_tokens": 20                 # Minimum number of tokens needed
    },
    ##################
    #   Swirl mask   #
    ##################
    "swirl-mask": {
        "id": generate_uint15_hash('swirl-mask'),
        "abbreviation": "msk",
        "img_size": 128,
        "in_channels": 1,
        "type": "img",
        # Tokenizer parameters
        "patchSize": 8,                 # Used patch size
        "effectivePatchSize": 8,        # Effective patch size (for Multi-Modal Model) is determined by the patchSize and the spatial_compression factor of the cosmos tokenizer
        "vocabSize": None,              # Dictionary size of tokenizer
        "embed_dim": None,                # Embedding dim. of tokens (aka. quantized vectors)
        # Masking
        "input_alphas": [1.0, 10.0],    # Dirichlet concentration parameter for input
        "target_alphas": [1.0, 10.0],   # Dirichlet concentration parameter for target
        "max_tokens": 256,              # Maximum number of tokens possible
        "min_tokens": 32                # Minimum number of tokens needed
    },
}