from datasets import load_dataset
for name, repo, split in [('imagenet_o', 'cais/imagenet-o', 'test'), ('openimage_o', 'torch-uncertainty/Openimage-O', 'train'), ('inaturalist', 'torch-uncertainty/inaturalist', 'train'), ('textures', 'torch-uncertainty/Texture', 'train'), ('ssb_hard', 'detectors/ssb_hard-ood', 'train')]:
    try:
        ds = load_dataset(repo, split=split, verification_mode='no_checks', trust_remote_code=True)
        print(f'OK: {name} ({len(ds)} examples)')
    except Exception as e:
        print(f'FAIL: {name} -- {type(e).__name__}')
