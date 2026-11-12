"""Map a prediction from the cropped network grid back to the original CT grid.

``offset_spatial_crop`` and ``cropped2ori`` are copied verbatim (logic-wise) from the organizers'
``inference.py`` (GDP-HMM_AAPMChallenge, MIT licence) so that exported predictions match what the
official evaluation expects: float array of the ORIGINAL image size, in Gy, one ``<id>_pred.npy`` per case.
"""
import numpy as np


def offset_spatial_crop(roi_center=None, roi_size=None):
    if roi_center is None or roi_size is None:
        raise ValueError("Both `roi_center` and `roi_size` must be specified.")
    roi_center = [int(round(c)) for c in roi_center]
    roi_size = [int(round(s)) for s in roi_size]
    start, end = [], []
    for center, size in zip(roi_center, roi_size):
        half_size = size // 2
        start_i = max(center - half_size, 0)
        end_i = max(start_i + size, start_i)
        start.append(start_i)
        end.append(end_i)
    return start, end


def cropped2ori(crop_data, ori_size, isocenter, trans_in_size):
    """crop_data: array of shape trans_in_size (the loader's ``in_size``); returns array of shape ori_size."""
    assert (np.array(trans_in_size) == np.array(crop_data.shape)).all()
    start_coords, end_coords = offset_spatial_crop(roi_center=isocenter, roi_size=trans_in_size)
    crop_start, crop_end = [], []
    for i in range(len(ori_size)):  # remove the padding
        if end_coords[i] > ori_size[i]:
            diff = end_coords[i] - ori_size[i]
            crop_start.append(diff // 2)
            crop_end.append(crop_data.shape[i] - diff + diff // 2)
        else:
            crop_start.append(0)
            crop_end.append(crop_data.shape[i])
    crop_data = crop_data[crop_start[0]:crop_end[0], crop_start[1]:crop_end[1], crop_start[2]:crop_end[2]]
    pad_out = np.zeros(ori_size)
    pad_out[start_coords[0]:end_coords[0], start_coords[1]:end_coords[1], start_coords[2]:end_coords[2]] = crop_data
    return pad_out
