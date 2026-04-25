"""
plate_validator.py - 车牌规则校验与纠错模块
"""

import re
import logging

logger = logging.getLogger(__name__)

PROVINCE_CHARS = set('京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼')
PLATE_LETTERS = set('ABCDEFGHJKLMNPQRSTUVWXYZ')

OCR_CORRECTIONS_TO_LETTER = {
    '0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B',
}

REGULAR_PLATE_PATTERN = re.compile(r'^[\u4e00-\u9fff][A-Z][A-Z0-9]{5}$')
NEW_ENERGY_PLATE_PATTERN = re.compile(r'^[\u4e00-\u9fff][A-Z][A-Z0-9]{6}$')


class PlateValidator:
    """车牌校验器"""

    def validate(self, plate_text: str) -> dict:
        if not plate_text:
            return {'original': plate_text, 'corrected': plate_text,
                    'is_valid': False, 'score': 0.0, 'plate_type': 'unknown', 'issues': ['空车牌']}

        cleaned = plate_text.replace(' ', '').replace('-', '').replace('·', '').replace('•', '').upper()
        issues = []
        score = 1.0

        if len(cleaned) > 0 and cleaned[0] not in PROVINCE_CHARS:
            issues.append(f'无效省份: {cleaned[0]}')
            score -= 0.3

        if len(cleaned) == 7:
            plate_type = 'regular'
        elif len(cleaned) == 8:
            plate_type = 'new_energy'
        else:
            plate_type = 'unknown'
            issues.append(f'异常长度: {len(cleaned)}')
            score -= 0.3

        corrected = self._try_correct(cleaned)

        if plate_type == 'regular' and not REGULAR_PLATE_PATTERN.match(corrected):
            issues.append('格式不匹配')
            score -= 0.2
        elif plate_type == 'new_energy' and not NEW_ENERGY_PLATE_PATTERN.match(corrected):
            issues.append('格式不匹配')
            score -= 0.2

        if len(corrected) >= 2 and corrected[1] not in PLATE_LETTERS:
            issues.append(f'第二位非有效字母: {corrected[1]}')
            score -= 0.2

        if corrected != cleaned:
            score -= 0.05

        score = max(0.0, min(1.0, score))
        is_valid = score >= 0.5 and len(issues) <= 1

        return {'original': plate_text, 'corrected': corrected, 'is_valid': is_valid,
                'score': score, 'plate_type': plate_type, 'issues': issues}

    def _try_correct(self, text: str) -> str:
        if len(text) < 7:
            return text
        chars = list(text)
        if len(chars) > 1 and chars[1].isdigit() and chars[1] in OCR_CORRECTIONS_TO_LETTER:
            chars[1] = OCR_CORRECTIONS_TO_LETTER[chars[1]]
        return ''.join(chars)

    def batch_validate(self, plates: list) -> list:
        return [self.validate(p) for p in plates]
