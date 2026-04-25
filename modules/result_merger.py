"""
result_merger.py - 多帧融合、投票与去重模块

将同一车辆的多帧识别结果合并，通过投票确定最终车牌号。
"""

import logging
from collections import defaultdict, Counter

logger = logging.getLogger(__name__)


class ResultMerger:
    """结果融合与去重器"""

    def __init__(self, min_plate_votes: int = 2, time_merge_threshold: float = 10.0):
        self.min_plate_votes = min_plate_votes
        self.time_merge_threshold = time_merge_threshold

    def merge_vehicle_results(self, vehicle_records: dict) -> list:
        """
        对所有车辆记录进行多帧投票和去重

        Args:
            vehicle_records: {
                track_id: {
                    'plates': [{'plate': str, 'confidence': float, 'frame_idx': int, ...}],
                    'frames': [frame_idx, ...],
                    'best_frame_idx': int,
                    'best_vehicle_roi': np.ndarray,
                    'best_plate_roi': np.ndarray,
                    'first_timestamp': str,
                    'vehicle_bbox': [x1,y1,x2,y2],
                    'class_name': str,
                }
            }

        Returns:
            list of dict: 最终去重后的结果列表
        """
        merged = []

        for track_id, record in vehicle_records.items():
            plates_data = record.get('plates', [])
            if not plates_data:
                # 没有识别到车牌的车辆
                merged.append({
                    'vehicle_id': f'vehicle_{track_id:03d}',
                    'track_id': track_id,
                    'plate': '未识别',
                    'confidence': 0.0,
                    'plate_type': 'unknown',
                    'vote_count': 0,
                    'total_frames': len(record.get('frames', [])),
                    'timestamp': record.get('first_timestamp', '00:00:00.000'),
                    'frame_index': record.get('best_frame_idx', 0),
                    'class_name': record.get('class_name', ''),
                    'best_vehicle_roi': record.get('best_vehicle_roi'),
                    'best_plate_roi': record.get('best_plate_roi'),
                    'vehicle_bbox': record.get('vehicle_bbox', []),
                })
                continue

            # 多帧投票
            voted = self._vote_plates(plates_data)
            best_plate = voted['plate']
            best_confidence = voted['confidence']

            # 找到该车牌对应的最佳帧
            best_frame_data = self._find_best_frame(plates_data, best_plate)

            merged.append({
                'vehicle_id': f'vehicle_{track_id:03d}',
                'track_id': track_id,
                'plate': best_plate,
                'confidence': round(best_confidence, 4),
                'plate_type': voted.get('plate_type', 'unknown'),
                'vote_count': voted['count'],
                'total_frames': len(record.get('frames', [])),
                'timestamp': record.get('first_timestamp', '00:00:00.000'),
                'frame_index': best_frame_data.get('frame_idx', record.get('best_frame_idx', 0)),
                'class_name': record.get('class_name', ''),
                'best_vehicle_roi': best_frame_data.get('vehicle_roi', record.get('best_vehicle_roi')),
                'best_plate_roi': best_frame_data.get('plate_roi', record.get('best_plate_roi')),
                'vehicle_bbox': record.get('vehicle_bbox', []),
            })

        # 去重: 合并识别到相同车牌的不同 track_id
        deduped = self._dedup_by_plate(merged)

        # 按时间戳排序
        deduped.sort(key=lambda x: x.get('timestamp', ''))

        # 重新编号
        for i, item in enumerate(deduped):
            item['vehicle_id'] = f'vehicle_{i + 1:03d}'

        logger.info(f"融合完成: {len(vehicle_records)} 个跟踪目标 → {len(deduped)} 个唯一车辆")
        return deduped

    def _vote_plates(self, plates_data: list) -> dict:
        """多帧投票确定最终车牌"""
        plate_counter = Counter()
        plate_confidences = defaultdict(list)
        plate_types = {}

        for p in plates_data:
            plate = p.get('corrected_plate', p.get('plate', ''))
            if not plate or plate == '未识别':
                continue
            plate_counter[plate] += 1
            plate_confidences[plate].append(p.get('confidence', 0))
            if 'plate_type' in p:
                plate_types[plate] = p['plate_type']

        if not plate_counter:
            return {'plate': '未识别', 'confidence': 0.0, 'count': 0}

        # 计算综合得分
        scores = {}
        max_count = max(plate_counter.values())
        for plate, count in plate_counter.items():
            confs = plate_confidences[plate]
            freq_score = count / max_count if max_count > 0 else 0
            avg_conf = sum(confs) / len(confs) if confs else 0
            max_conf = max(confs) if confs else 0
            # 最终分数 = 0.4*频率 + 0.3*平均置信度 + 0.2*最高置信度 + 0.1*规则
            validity = 1.0 if len(plate) in (7, 8) else 0.5
            scores[plate] = 0.4 * freq_score + 0.3 * avg_conf + 0.2 * max_conf + 0.1 * validity

        best_plate = max(scores, key=scores.get)
        confs = plate_confidences[best_plate]

        return {
            'plate': best_plate,
            'confidence': max(confs) if confs else 0.0,
            'count': plate_counter[best_plate],
            'plate_type': plate_types.get(best_plate, 'unknown'),
        }

    def _find_best_frame(self, plates_data: list, target_plate: str) -> dict:
        """找到目标车牌的最佳帧数据"""
        best = None
        best_conf = -1
        for p in plates_data:
            plate = p.get('corrected_plate', p.get('plate', ''))
            if plate == target_plate and p.get('confidence', 0) > best_conf:
                best_conf = p['confidence']
                best = p
        return best or {}

    def _dedup_by_plate(self, results: list) -> list:
        """根据车牌号去重"""
        plate_groups = defaultdict(list)
        for r in results:
            plate = r.get('plate', '未识别')
            plate_groups[plate].append(r)

        deduped = []
        for plate, group in plate_groups.items():
            if plate == '未识别':
                deduped.extend(group)
                continue
            # 同一车牌取置信度最高的
            best = max(group, key=lambda x: x.get('confidence', 0))
            best['vote_count'] = sum(g.get('vote_count', 0) for g in group)
            best['total_frames'] = sum(g.get('total_frames', 0) for g in group)
            deduped.append(best)

        return deduped
