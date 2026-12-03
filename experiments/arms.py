"""Exploratory arm definitions (overrides of pico2.training.train.DEFAULT).  Validation split only.

AUX_ALL is the full belief-supervision set.  Noise configs use the structured corruption mixture
(flip / false wall / missing wall / dropout) on the fly and flip corruption for DAgger on-policy states.
"""
AUX_ALL = {"occ": 0.5, "res": 0.5, "vis": 0.25, "fr": 0.25, "pred": 0.25}
NOISE_CUR = {"schedule": "curriculum", "pmax": 0.15, "mech": "mixed", "clean_frac": 0.25}
NOISE_UNI = {"schedule": "uniform", "pmax": 0.15, "mech": "mixed", "clean_frac": 0.25}
NOISE_FIX = {"schedule": "fixed", "pmax": 0.05, "mech": "mixed", "clean_frac": 0.25}

ARMS = {
    # P2-002..005 / P2-006 core 2x2 (+ consistency)
    "A_base": {},
    "B_belief": {"aux": AUX_ALL},
    "C_noise": {"noise": NOISE_CUR},
    "D_belief_noise": {"aux": AUX_ALL, "noise": NOISE_CUR},
    "E_belief_noise_cons": {"aux": AUX_ALL, "noise": NOISE_CUR, "cons": 0.5},
    # P2-007 schedule comparison (on top of belief supervision)
    "F_uniform": {"aux": AUX_ALL, "noise": NOISE_UNI},
    "G_fixed": {"aux": AUX_ALL, "noise": NOISE_FIX},
    # single-head ablations (P2-002/003/004/005) on top of noise curriculum
    "H_occ_only": {"aux": {"occ": 0.5}, "noise": NOISE_CUR},
    "I_vis_only": {"aux": {"vis": 0.25}, "noise": NOISE_CUR},
    "J_fr_only": {"aux": {"fr": 0.25}, "noise": NOISE_CUR},
    "K_pred_only": {"aux": {"pred": 0.25}, "noise": NOISE_CUR},
    "L_res_only": {"aux": {"res": 0.5}, "noise": NOISE_CUR},
    # QAT control (P2-010): no QAT, PTQ at export
    "M_noqat": {"aux": AUX_ALL, "noise": NOISE_CUR, "qat_bits": 0},
}
