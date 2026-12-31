from attacks.fgsm import attack as fgsm_attack
from attacks.ifgsm import attack as ifgsm_attack
from attacks.masked_fgsm import attack as masked_fgsm_attack
from attacks.uap import attack as uap_attack
from attacks.uap import read_uap_patch

# Gradient attacks share the signature attack(image, model, metric_range, device, eps)
GRADIENT_ATTACKS = {
    'fgsm': fgsm_attack,
    'ifgsm': ifgsm_attack,
    'masked_fgsm': masked_fgsm_attack,
}

ATTACK_NAMES = {
    'fgsm': 'FGSM',
    'ifgsm': 'I-FGSM',
    'masked_fgsm': 'Masked FGSM',
    'uap': 'UAP',
}
