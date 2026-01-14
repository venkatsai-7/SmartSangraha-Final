"""
alerts.py: Handles per-zone density threshold configuration and alert logic.
"""
import cv2
import numpy as np

class ZoneAlertManager:
    def __init__(self, zones):
        """
        zones: dict of zone_name -> {'polygon': np.array, 'threshold': float}
        """
        self.zones = zones
        self.alert_states = {name: False for name in zones}
        self.zone_areas = {name: float(abs(cv2.contourArea(z['polygon']))) for name, z in zones.items()}

    def check_density(self, detections_by_zone):
        """
        detections_by_zone: dict of zone_name -> list of bounding boxes (xyxy)
        Returns: dict of zone_name -> {'density': float, 'alert': bool}
        """
        results = {}
        for name, bboxes in detections_by_zone.items():
            total_box_area = sum(max(0, bb[2]-bb[0]) * max(0, bb[3]-bb[1]) for bb in bboxes)
            zone_area = self.zone_areas.get(name, 1.0)
            density = total_box_area / zone_area if zone_area > 0 else 0.0
            threshold = self.zones[name]['threshold']
            alert = density >= threshold
            # Alert state management
            if alert and not self.alert_states[name]:
                self.alert_states[name] = True
            elif not alert:
                self.alert_states[name] = False
            results[name] = {'density': density, 'alert': alert}
        return results
