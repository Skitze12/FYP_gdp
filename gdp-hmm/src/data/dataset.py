"""GDP-HMM dataset.

Adapted from the organizers' ``data_loader.py`` (GDP-HMM_AAPMChallenge, MIT licence), which itself is
adapted from Flexible-cm GAN (Gao et al., CVPR 2023) - please cite them (see README).

Changes vs. the original:
  * registered in DATASETS, config-driven (``cfg.data``)
  * split names are mapped through ``data.splits`` (our phase -> value of the csv ``dev_split`` column)
  * ``debug_n`` for quick runs
  * ``clip_max_rel_rx`` (default None = unclipped, i.e. what the baseline effectively did): fixes the units of the baseline's inactive 1.2 x Rx clip when set
  * outputs are cast to float32 and ``body`` is returned explicitly (needed by the metrics)
  * the augmentation object is local instead of being stored on ``self`` per call

Needs ``src/data/toolkit.py`` = copy of the baseline ``toolkit.py`` (augmentations, combine_oar, combine_ptv).
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from ..utils.registry import DATASETS

try:
    from . import toolkit as _toolkit
    _TOOLKIT_IMPORT_ERROR = None
except ImportError as _e:
    _toolkit = None
    _TOOLKIT_IMPORT_ERROR = _e

HaN_OAR_LIST = ['Cochlea_L', 'Cochlea_R', 'Eyes', 'Lens_L', 'Lens_R', 'OpticNerve_L', 'OpticNerve_R', 'Chiasm', 'LacrimalGlands', 'BrachialPlexus', 'Brain', 'BrainStem_03', 'Esophagus', 'Lips', 'Lungs', 'Trachea', 'Posterior_Neck', 'Shoulders', 'Larynx-PTV', 'Mandible-PTV', 'OCavity-PTV', 'ParotidCon-PTV', 'ParotidIps-PTV', 'Parotids-PTV', 'PharConst-PTV', 'Submand-PTV', 'SubmandL-PTV', 'SubmandR-PTV', 'Thyroid-PTV', 'SpinalCord_05']
HaN_OAR_DICT = {HaN_OAR_LIST[i]: (i + 1) for i in range(len(HaN_OAR_LIST))}
Lung_OAR_LIST = ["PTV_Ring.3-2", "Total Lung-GTV", "SpinalCord", "Heart", "LAD", "Esophagus", "BrachialPlexus", "GreatVessels", "Trachea", "Body_Ring0-3"]
Lung_OAR_DICT = {Lung_OAR_LIST[i]: (i + 10) for i in range(len(Lung_OAR_LIST))}

_EVAL_PHASES = ("val", "valid", "test", "external_test")


@DATASETS.register("gdp_hmm")
class GDPHMMDataset(Dataset):
    def __init__(self, cfg, phase):
        if _toolkit is None:
            raise ImportError(
                "Could not import src/data/toolkit.py. Copy third_party/gdp_hmm_baseline/toolkit.py to "
                f"src/data/toolkit.py (original error: {_TOOLKIT_IMPORT_ERROR})"
            ) from _TOOLKIT_IMPORT_ERROR

        self.cfg = cfg
        self.phase = phase

        df = pd.read_csv(cfg["csv_root"])
        split_value = cfg.get("splits", {}).get(phase, phase)
        df = df.loc[df["dev_split"] == split_value]
        
        bad = set(str(x) for x in (cfg.get("exclude_ids", []) or []))
        if bad:
            df = df[~df["npz_path"].map(
                lambda p: os.path.basename(
                    str(p).replace("\\", "/")
                ).replace(".npz", "")
            ).isin(bad)]
    
        if cfg.get("debug_n"):
            df = df.head(int(cfg["debug_n"]))
        if len(df) == 0:
            raise ValueError(f"No rows with dev_split == '{split_value}' in {cfg['csv_root']} (phase '{phase}')")
        bad = set(str(x) for x in (cfg.get("exclude_ids", []) or []))
        
        self.data_list = df["npz_path"].tolist()
        self.site_list = df["site"].tolist()
        self.cohort_list = df["cohort"].tolist()
        with open(cfg["scale_dose_dict"]) as f:
            self.scale_dose_dict = json.load(f)
        with open(cfg["pat_obj_dict"]) as f:
            self.pat_obj_dict = json.load(f)

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        cfg, tk = self.cfg, _toolkit
        data_path = self.data_list[index]
        ID = os.path.basename(str(data_path)).replace(".npz", "")
        PatientID = ID.split("+")[0]
        if len(str(PatientID)) < 3:
            PatientID = f"{PatientID:0>3}"

        data_npz = np.load(data_path, allow_pickle=True)
        In_dict = dict(data_npz)["arr_0"].item()
        In_dict["img"] = np.clip(In_dict["img"], cfg["down_HU"], cfg["up_HU"]) / cfg["denom_norm_HU"]
        ori_img_size = In_dict["img"].shape

        if "dose" in In_dict.keys():
            ptv_highdose = self.scale_dose_dict[PatientID]["PTV_High"]["PDose"]
            In_dict["dose"] = In_dict["dose"] * In_dict["dose_scale"]
            ptv_high_opt = self.scale_dose_dict[PatientID]["PTV_High"]["OPTName"]
            # scale so that D97 of the high-dose PTV equals the prescription
            norm_scale = ptv_highdose / (np.percentile(In_dict["dose"][In_dict[ptv_high_opt].astype("bool")], 3) + 1e-5)
            In_dict["dose"] = In_dict["dose"] * norm_scale / cfg["dose_div_factor"]
            # The baseline had np.clip(dose, 0, Rx_Gy * 1.2) HERE, but `dose` is already divided by dose_div_factor (network units) while the bound was
            # in Gy, so the clip never fired and the labels were effectively unclipped. The default (None) keeps exactly that behaviour.
            # clip_max_rel_rx: e.g. 1.2 -> clip the target at 1.2 x Rx, with the bound converted to network units. Treat it as a modelling decision (ablate it).
            # Dose is already normalised by dose_div_factor here.
            # Preserve the baseline's non-negative dose constraint.
            clip_rel = cfg.get("clip_max_rel_rx", None)
            if clip_rel is not None and self.phase == "train":
                clip_rel = float(clip_rel)
                if clip_rel <= 0:
                    raise ValueError("clip_max_rel_rx must be positive or None")
                upper = ptv_highdose * clip_rel / cfg["dose_div_factor"]
                In_dict["dose"] = np.clip(In_dict["dose"], 0, upper)
            else:
                In_dict["dose"] = np.maximum(In_dict["dose"], 0)
                
        isocenter = In_dict["isocenter"]
        angle_plate_3D = np.zeros(In_dict["img"].shape)
        z_begin = max(0, int(isocenter[0]) - 5)
        z_end = min(angle_plate_3D.shape[0], int(isocenter[0]) + 5)
        if "angle_plate" not in In_dict.keys():
            print(" **************** angle_plate error in ", data_path)
            In_dict["angle_plate"] = np.ones(In_dict["img"][0].shape)
        d3_plate = np.repeat(In_dict["angle_plate"][np.newaxis, :, :], z_end - z_begin, axis=0)
        if d3_plate.shape[1] != angle_plate_3D.shape[1] or d3_plate.shape[2] != angle_plate_3D.shape[2]:
            d3_plate = ndimage.zoom(
                d3_plate, (1, angle_plate_3D.shape[1] / d3_plate.shape[1], angle_plate_3D.shape[2] / d3_plate.shape[2]), order=0
            )
        angle_plate_3D[z_begin:z_end] = d3_plate
        In_dict["angle_plate"] = angle_plate_3D

        keys = []
        for key in list(In_dict.keys()):
            v = In_dict[key]
            if isinstance(v, np.ndarray) and v.ndim == 3:
                In_dict[key] = torch.from_numpy(v.astype("float"))[None]
                keys.append(key)

        if self.phase == "train":
            if not cfg.get("with_aug", True):
                aug = tk.tt_augmentation(keys, cfg["in_size"], cfg["out_size"], isocenter)
            else:
                aug = tk.tr_augmentation(keys, cfg["in_size"], cfg["out_size"], isocenter)
        else:
            aug = tk.tt_augmentation(keys, cfg["in_size"], cfg["out_size"], isocenter)
        In_dict = aug(In_dict)

        if self.site_list[index] < 1.5:
            OAR_LIST, OAR_DICT = HaN_OAR_LIST, HaN_OAR_DICT
        else:
            OAR_LIST, OAR_DICT = Lung_OAR_LIST, Lung_OAR_DICT

        try:
            need_list = self.pat_obj_dict[ID.split("+")[0]]
        except KeyError:
            need_list = OAR_LIST
            print(ID.split("+")[0], "-------------not in the pat_obj_dict")
        comb_oar, cat_oar = tk.combine_oar(In_dict, need_list, cfg["norm_oar"], OAR_DICT)

        opt_dose_dict, dose_dict = {}, {}
        for key in self.scale_dose_dict[PatientID].keys():
            if key in ["PTV_High", "PTV_Mid", "PTV_Low"]:
                entry = self.scale_dose_dict[PatientID][key]
                opt_dose_dict[entry["OPTName"]] = entry["PDose"] / cfg["dose_div_factor"]
                if key != "PTV_High":
                    dose_dict[entry["StructName"]] = entry["PDose"] / cfg["dose_div_factor"]
                else:
                    dose_dict[entry["OPTName"]] = entry["PDose"] / cfg["dose_div_factor"]

        comb_optptv, prs_opt, cat_optptv = tk.combine_ptv(In_dict, opt_dose_dict)
        comb_ptv, _, cat_ptv = tk.combine_ptv(In_dict, dose_dict)

        out = {}
        out["angle_plate"] = In_dict["angle_plate"]
        out["beam_plate"] = In_dict["beam_plate"]
        out["body"] = In_dict["Body"].float()
        if "dose" in In_dict.keys():
            out["label"] = (In_dict["dose"] * In_dict["Body"]).float()
        out["prompt"] = torch.tensor([In_dict["isVMAT"], len(prs_opt), self.site_list[index], self.cohort_list[index]]).float()
        prompt_extend = out["prompt"][None, :, None, None].repeat(
            1, cfg["out_size"][0] // 4, cfg["out_size"][1], cfg["out_size"][2]
        )

        if cfg["CatStructures"]:
            parts = (cat_optptv, cat_ptv, cat_oar, In_dict["Body"], In_dict["img"], out["beam_plate"], out["angle_plate"], prompt_extend)
        else:
            parts = (comb_optptv, comb_ptv, comb_oar, In_dict["Body"], In_dict["img"], out["beam_plate"], out["angle_plate"], prompt_extend)
        out["data"] = torch.cat(parts, dim=0).float()

        if cfg.get("return_structure_stacks", False):
            out["oar"] = cat_oar
            out["ptv"] = cat_ptv
            out["optptv"] = cat_optptv

        prescribed = [self.scale_dose_dict[PatientID]["PTV_High"]["PDose"]]
        for k in ("PTV_Mid", "PTV_Low"):
            prescribed.append(self.scale_dose_dict[PatientID][k]["PDose"] if k in self.scale_dose_dict[PatientID] else 0)
        out["prescrbed_dose"] = torch.tensor(prescribed).float()  # key spelling kept from the baseline

        out["id"] = ID
        out["ori_img_size"] = torch.tensor(ori_img_size)
        out["ori_isocenter"] = torch.tensor(isocenter)
        return out
