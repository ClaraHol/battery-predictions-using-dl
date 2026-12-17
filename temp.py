import torch

data = torch.load(
    "project/models/Validation_results/validation_25R.pt",
    map_location="cpu",
    weights_only=False,
)

def inspect(obj, name="data"):
    if isinstance(obj, dict):
        for key, value in obj.items():
            inspect(value, f"{name}.{key}")
    elif isinstance(obj, (tuple, list)):
        print(f"{name}: {type(obj).__name__}, length={len(obj)}")
        for i, value in enumerate(obj[:5]):
            inspect(value, f"{name}[{i}]")
    elif hasattr(obj, "shape"):
        print(f"{name}: shape={obj.shape}, dtype={obj.dtype}")
    else:
        print(f"{name}: {type(obj).__name__}")

inspect(data)

for i, name in enumerate(data["parameter_names"]):
    print(f"\n{name}")

    for key in ["theta_true", "nsf_predictions", "mlp_predictions"]:
        v = data[key][:, i]
        print(
            f"  {key:16s}: "
            f"min={v.min():.6g}, "
            f"max={v.max():.6g}, "
            f"mean={v.mean():.6g}"
        )

    print(
        f"  Prior: [{data['prior_min'][i]:.6g}, "
        f"{data['prior_max'][i]:.6g}]"
    )