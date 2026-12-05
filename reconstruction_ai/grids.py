"""Exact cell-constant projection onto a common finer reference label grid."""


def project_prediction(prediction,shape):
    native=prediction["depth_mm"].shape[-2:]
    if tuple(native)==tuple(shape):return prediction
    if shape[0]%native[0] or shape[1]%native[1] or shape[0]<native[0] or shape[1]<native[1]:
        raise ValueError("use an explicit common reference grid at least as fine as every model, with integer refinement")
    fy,fx=shape[0]//native[0],shape[1]//native[1]
    # No interpolation/coarsening of ground truth or invented high-resolution
    # information: each predicted cell remains constant on its subcells.
    return {k:v.repeat_interleave(fy,-2).repeat_interleave(fx,-1) for k,v in prediction.items()}
