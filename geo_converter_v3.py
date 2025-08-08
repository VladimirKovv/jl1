#!/usr/bin/env python3
"""
Конвертер пиксельных координат углов полигона в географические координаты
Версия 2.0 - Использует 3 опорные точки для высокоточного преобразования
Земельный участок: 50:12:0080109:86

Исправления:
- Использование float64 вместо float32 для повышения точности
- Корректный расчёт погрешности в методе estimate_accuracy
- Улучшенная формула оценки ошибок на основе реального масштаба

python geo_converter_v2.py --corners polygon_corners.json --reference-corners 27,34,1 --reference-coords "55.9814277,37.6111216;55.9833219,37.6102896;55.9838622,37.6032124"
"""

import numpy as np
import json
import math
import argparse
import sys
import os
from typing import Dict, List, Tuple
from datetime import datetime


class GeoConverterV2:
    """Конвертер координат с триангуляцией по 3 опорным точкам"""

    def __init__(self):
        # Константы для геодезических расчётов
        self.EARTH_RADIUS_M = 6371000  # Средний радиус Земли в метрах

        # Параметры валидации
        self.max_error_threshold = 0.05  # Максимальная допустимая ошибка 5%

    def load_corners(self, json_path: str) -> Dict:
        """Загрузка углов из JSON файла"""
        print(f"\n📂 Загрузка углов из: {json_path}")

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Валидация структуры JSON
        if not isinstance(data, dict) or 'polygon' not in data or not isinstance(data['polygon'], dict) \
           or 'corners' not in data['polygon'] or not isinstance(data['polygon']['corners'], list):
            raise ValueError("Некорректный формат JSON: ожидаются поля 'polygon.corners' (список).")

        corners = data['polygon']['corners']
        print(f"✓ Загружено {len(corners)} углов")

        return data

    def parse_reference_points(self,
                               corner_numbers: List[int],
                               corner_coords: List[Tuple[float, float]],
                               all_corners: List[Dict]) -> List[Dict]:
        """
        Подготовка опорных точек

        Args:
            corner_numbers: Номера опорных углов
            corner_coords: Географические координаты опорных углов
            all_corners: Все углы из JSON

        Returns:
            Список опорных точек с полной информацией
        """
        reference_points = []

        for num, (lat, lon) in zip(corner_numbers, corner_coords):
            # Индекс в массиве (номера с 1, индексы с 0)
            idx = num - 1
            if idx < 0 or idx >= len(all_corners):
                raise ValueError(f"Неверный номер угла: {num}")

            corner = all_corners[idx]

            reference_points.append({
                'number': num,
                'pixel': {'x': corner['x'], 'y': corner['y']},
                'geo': {'lat': lat, 'lon': lon}
            })

            print(f"📍 Опорная точка #{num}: "
                  f"({corner['x']}, {corner['y']}) → "
                  f"({lat:.7f}°, {lon:.7f}°)")

        return reference_points

    def calculate_transformation_matrix(self, reference_points: List[Dict]) -> Dict:
        """
        Вычисление матрицы афинного преобразования по 3 точкам

        Афинное преобразование:
        [x']   [a b c] [x]
        [y'] = [d e f] [y]
        [1 ]   [0 0 1] [1]

        Args:
            reference_points: Список из 3 опорных точек

        Returns:
            Параметры преобразования
        """
        print(f"\n🔧 Вычисление параметров преобразования...")

        # Извлекаем координаты - ИСПОЛЬЗУЕМ float64 для повышенной точности
        src_points = np.array([[p['pixel']['x'], p['pixel']['y']]
                               for p in reference_points], dtype=np.float64)

        # Преобразуем географические координаты в метрическую проекцию
        # относительно центральной точки
        center_lat = np.mean([p['geo']['lat'] for p in reference_points])
        center_lon = np.mean([p['geo']['lon'] for p in reference_points])

        dst_points = []
        for p in reference_points:
            x_m, y_m = self.geo_to_meters(p['geo']['lat'], p['geo']['lon'],
                                          center_lat, center_lon)
            dst_points.append([x_m, y_m])
        dst_points = np.array(dst_points, dtype=np.float64)

        # Вычисляем афинную матрицу преобразования
        # Для 3 точек можем точно решить систему уравнений
        A = np.zeros((6, 6), dtype=np.float64)
        b = np.zeros(6, dtype=np.float64)

        for i in range(3):
            # Уравнения для x
            A[i * 2, 0] = src_points[i, 0]  # x
            A[i * 2, 1] = src_points[i, 1]  # y
            A[i * 2, 2] = 1  # 1
            b[i * 2] = dst_points[i, 0]  # x'

            # Уравнения для y
            A[i * 2 + 1, 3] = src_points[i, 0]  # x
            A[i * 2 + 1, 4] = src_points[i, 1]  # y
            A[i * 2 + 1, 5] = 1  # 1
            b[i * 2 + 1] = dst_points[i, 1]  # y'

        # Решаем систему
        params = np.linalg.solve(A, b)

        # Формируем матрицу преобразования
        transform_matrix = np.array([
            [params[0], params[1], params[2]],
            [params[3], params[4], params[5]],
            [0, 0, 1]
        ], dtype=np.float64)

        # Вычисляем масштабы и поворот из матрицы
        scale_x = np.sqrt(params[0] ** 2 + params[3] ** 2)
        scale_y = np.sqrt(params[1] ** 2 + params[4] ** 2)
        rotation = np.arctan2(params[3], params[0]) * 180 / np.pi

        print(f"✓ Масштаб X: {scale_x:.2f} м/пиксель")
        print(f"✓ Масштаб Y: {scale_y:.2f} м/пиксель")
        print(f"✓ Поворот: {rotation:.2f}°")

        # Валидация преобразования
        errors = self.validate_transformation(src_points, dst_points, transform_matrix)

        return {
            'matrix': transform_matrix,
            'center_lat': center_lat,
            'center_lon': center_lon,
            'scale_x': scale_x,
            'scale_y': scale_y,
            'rotation': rotation,
            'params': params,
            'validation_errors': errors
        }

    def validate_transformation(self, src_points: np.ndarray,
                                dst_points: np.ndarray,
                                matrix: np.ndarray) -> Dict:
        """
        Валидация точности преобразования

        Args:
            src_points: Исходные пиксельные координаты
            dst_points: Целевые метрические координаты
            matrix: Матрица преобразования

        Returns:
            Статистика ошибок
        """
        print(f"\n🔍 Валидация преобразования...")

        errors = []

        for i, (src, dst) in enumerate(zip(src_points, dst_points)):
            # Применяем преобразование
            src_h = np.array([src[0], src[1], 1], dtype=np.float64)
            pred = matrix @ src_h
            pred = pred[:2]

            # Вычисляем ошибку
            error = np.linalg.norm(pred - dst)
            errors.append(error)

            print(f"  Точка {i + 1}: ошибка = {error:.2f} м")

        # Статистика
        mean_error = np.mean(errors)
        max_error = np.max(errors)

        # Проверка взаимных расстояний (без SciPy)
        def pairwise_distances(pts: np.ndarray) -> np.ndarray:
            d01 = np.linalg.norm(pts[0] - pts[1])
            d02 = np.linalg.norm(pts[0] - pts[2])
            d12 = np.linalg.norm(pts[1] - pts[2])
            return np.array([
                [0.0, d01, d02],
                [d01, 0.0, d12],
                [d02, d12, 0.0]
            ], dtype=np.float64)

        src_distances = pairwise_distances(src_points)
        dst_distances = pairwise_distances(dst_points)

        scale_ratios = []
        for i in range(3):
            for j in range(i + 1, 3):
                if src_distances[i, j] > 0:
                    ratio = dst_distances[i, j] / src_distances[i, j]
                    scale_ratios.append(ratio)

        scale_std = float(np.std(scale_ratios))
        scale_mean = float(np.mean(scale_ratios))

        print(f"\n📊 Статистика валидации:")
        print(f"  • Средняя ошибка: {mean_error:.2f} м")
        print(f"  • Максимальная ошибка: {max_error:.2f} м")
        if scale_mean > 1e-12:
            print(f"  • Средний масштаб: {scale_mean:.2f} м/пиксель")
            print(f"  • Разброс масштаба: {scale_std:.4f} ({scale_std / scale_mean * 100:.2f}%)")
        else:
            print(f"  • Средний масштаб: ~0 м/пиксель")
            print(f"  • Разброс масштаба: N/A (средний масштаб ≈ 0)")

        # Проверка качества
        quality = 'good' if (scale_mean > 1e-12 and (scale_std / scale_mean) < self.max_error_threshold) else 'warning'
        if quality == 'warning':
            print("⚠️ ВНИМАНИЕ: Большой разброс масштаба или средний масштаб ≈ 0! Возможно, карта искажена.")
        else:
            print("✅ Преобразование корректно!")

        return {
            'mean_error': float(mean_error),
            'max_error': float(max_error),
            'errors': errors,
            'scale_mean': float(scale_mean),
            'scale_std': float(scale_std),
            'quality': quality
        }

    def geo_to_meters(self, lat: float, lon: float,
                      center_lat: float, center_lon: float) -> Tuple[float, float]:
        """
        Преобразование географических координат в метры относительно центра

        Args:
            lat, lon: Координаты точки
            center_lat, center_lon: Центр координат

        Returns:
            (x, y) в метрах от центра
        """
        # Разница в градусах
        dlat = lat - center_lat
        dlon = lon - center_lon

        # Преобразование в метры с учётом кривизны Земли
        y = dlat * (self.EARTH_RADIUS_M * math.pi / 180)
        x = dlon * (self.EARTH_RADIUS_M * math.cos(math.radians(center_lat)) * math.pi / 180)

        return x, y

    def meters_to_geo(self, x_m: float, y_m: float,
                      center_lat: float, center_lon: float) -> Tuple[float, float]:
        """
        Преобразование метров в географические координаты

        Args:
            x_m, y_m: Координаты в метрах от центра
            center_lat, center_lon: Центр координат

        Returns:
            (lat, lon) в градусах
        """
        # Преобразование из метров в градусы
        dlat = y_m / (self.EARTH_RADIUS_M * math.pi / 180)
        dlon = x_m / (self.EARTH_RADIUS_M * math.cos(math.radians(center_lat)) * math.pi / 180)

        lat = center_lat + dlat
        lon = center_lon + dlon

        return lat, lon

    def transform_all_corners(self, all_corners: List[Dict],
                              transform_data: Dict) -> List[Dict]:
        """
        Преобразование всех углов используя вычисленную матрицу

        Args:
            all_corners: Все углы из JSON
            transform_data: Данные преобразования

        Returns:
            Список углов с географическими координатами
        """
        print(f"\n🔄 Преобразование всех {len(all_corners)} углов...")

        matrix = transform_data['matrix']
        center_lat = transform_data['center_lat']
        center_lon = transform_data['center_lon']

        geo_corners = []

        for i, corner in enumerate(all_corners):
            # Пиксельные координаты
            pixel_coords = np.array([corner['x'], corner['y'], 1], dtype=np.float64)

            # Применяем преобразование
            meter_coords = matrix @ pixel_coords
            x_m, y_m = meter_coords[0], meter_coords[1]

            # Преобразуем в географические координаты
            lat, lon = self.meters_to_geo(x_m, y_m, center_lat, center_lon)

            geo_corners.append({
                'number': i + 1,
                'pixel': {'x': corner['x'], 'y': corner['y']},
                'geo': {'lat': lat, 'lon': lon},
                'meters_from_center': {'x': x_m, 'y': y_m}
            })

            # Выводим прогресс
            if (i + 1) <= 3 or (i + 1) >= len(all_corners) - 2 or (i + 1) % 10 == 0:
                print(f"  Угол #{i + 1}: {lat:.7f}°, {lon:.7f}°")
            elif i == 3:
                print(f"  ...")

        print(f"✓ Преобразовано {len(geo_corners)} углов")

        return geo_corners

    def estimate_accuracy(self, geo_corners: List[Dict],
                          reference_points: List[Dict],
                          transform_data: Dict) -> Dict:
        """
        Оценка точности для каждого угла на основе расстояния от опорных точек
        ИСПРАВЛЕННАЯ ВЕРСИЯ с корректным пересчётом в метры

        Args:
            geo_corners: Все преобразованные углы
            reference_points: Опорные точки
            transform_data: Данные преобразования

        Returns:
            Статистика точности
        """
        print(f"\n📐 Оценка точности преобразования...")

        # Пиксельные координаты опорных точек
        ref_pixels = np.array([[p['pixel']['x'], p['pixel']['y']]
                               for p in reference_points], dtype=np.float64)

        accuracy_estimates = []

        for corner in geo_corners:
            # Расстояние до ближайшей опорной точки в пикселях
            corner_pixel = np.array([corner['pixel']['x'], corner['pixel']['y']], dtype=np.float64)
            distances = np.linalg.norm(ref_pixels - corner_pixel, axis=1)
            min_distance_px = np.min(distances)
            
            # ИСПРАВЛЕНО: Корректный пересчёт в метры через реальный масштаб
            # Средний масштаб для преобразования пикселей в метры
            avg_scale = (transform_data['scale_x'] + transform_data['scale_y']) / 2
            
            # Преобразуем расстояние в метры
            min_distance_m = min_distance_px * avg_scale
            
            # Оценка погрешности (растёт с расстоянием от опорных точек)
            # Базовая ошибка + дополнительная ошибка пропорционально расстоянию
            base_error = transform_data['validation_errors']['mean_error']
            
            # Более реалистичная формула:
            # - Базовая ошибка (ошибка на опорных точках)
            # - Добавляем 0.5% ошибки на каждые 100 метров (0.00005 на метр)
            # - Но не менее 0.5 метра (минимальная погрешность)
            additional_error = min_distance_m * 0.00005
            estimated_error = max(0.5, base_error + additional_error)

            corner['estimated_error_m'] = estimated_error
            accuracy_estimates.append(estimated_error)

        # Статистика
        mean_accuracy = np.mean(accuracy_estimates)
        max_accuracy = np.max(accuracy_estimates)
        min_accuracy = np.min(accuracy_estimates)

        print(f"✓ Средняя оценка погрешности: {mean_accuracy:.2f} м")
        print(f"✓ Диапазон: {min_accuracy:.2f} - {max_accuracy:.2f} м")

        # Дополнительная информация о распределении точек
        ref_numbers = {p['number'] for p in reference_points}
        on_reference = sum(1 for c in geo_corners if c['number'] in ref_numbers)
        print(f"✓ Точек на опорных углах: {on_reference}")
        print(f"✓ Точек вне опорных углов: {len(geo_corners) - on_reference}")

        return {
            'mean_error_m': mean_accuracy,
            'min_error_m': min_accuracy,
            'max_error_m': max_accuracy,
            'estimates': accuracy_estimates,
            'avg_scale_m_per_px': (transform_data['scale_x'] + transform_data['scale_y']) / 2
        }

    def calculate_polygon_properties(self, geo_corners: List[Dict]) -> Dict:
        """
        Вычисление свойств полигона

        Args:
            geo_corners: Список углов с географическими координатами

        Returns:
            Словарь со свойствами полигона
        """
        print(f"\n📊 Вычисление свойств полигона...")

        if len(geo_corners) < 3:
            return {}

        coords = [(c['geo']['lat'], c['geo']['lon']) for c in geo_corners]

        # Площадь (метод сферического избытка для больших полигонов)
        area = self.calculate_spherical_area(coords)

        # Периметр
        perimeter = 0
        n = len(coords)
        for i in range(n):
            lat1, lon1 = coords[i]
            lat2, lon2 = coords[(i + 1) % n]
            distance = self.haversine_distance(lat1, lon1, lat2, lon2)
            perimeter += distance

        # Центроид (более точный расчёт)
        center_lat = np.mean([c[0] for c in coords])
        center_lon = np.mean([c[1] for c in coords])

        # Границы
        lats = [c[0] for c in coords]
        lons = [c[1] for c in coords]

        properties = {
            'area_m2': area,
            'area_km2': area / 1_000_000,
            'area_hectares': area / 10_000,
            'perimeter_m': perimeter,
            'perimeter_km': perimeter / 1000,
            'center': {'lat': center_lat, 'lon': center_lon},
            'bounds': {
                'min_lat': min(lats),
                'max_lat': max(lats),
                'min_lon': min(lons),
                'max_lon': max(lons),
                'width_m': self.haversine_distance(center_lat, min(lons), center_lat, max(lons)),
                'height_m': self.haversine_distance(min(lats), center_lon, max(lats), center_lon)
            }
        }

        print(f"✓ Площадь: {properties['area_km2']:.3f} км² ({properties['area_hectares']:.2f} га)")
        print(f"✓ Периметр: {properties['perimeter_km']:.2f} км")
        print(f"✓ Размеры: {properties['bounds']['width_m']:.0f} × {properties['bounds']['height_m']:.0f} м")

        return properties

    def calculate_spherical_area(self, coords: List[Tuple[float, float]]) -> float:
        """
        Точный расчёт площади на сфере (формула сферического избытка)
        """
        if len(coords) < 3:
            return 0

        # Преобразуем в радианы
        coords_rad = [(math.radians(lat), math.radians(lon)) for lat, lon in coords]

        # Формула сферического избытка
        area = 0
        n = len(coords_rad)

        for i in range(n):
            j = (i + 1) % n
            lat1, lon1 = coords_rad[i]
            lat2, lon2 = coords_rad[j]

            area += (lon2 - lon1) * (2 + math.sin(lat1) + math.sin(lat2))

        area = abs(area) * self.EARTH_RADIUS_M ** 2 / 2

        return area

    def haversine_distance(self, lat1: float, lon1: float,
                           lat2: float, lon2: float) -> float:
        """
        Расстояние между двумя точками на сфере (формула гаверсинуса)
        """
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        c = 2 * math.asin(min(1, math.sqrt(a)))  # min(1, ...) для избежания ошибок округления

        return self.EARTH_RADIUS_M * c

    def save_results(self, geo_corners: List[Dict], properties: Dict,
                     transform_data: Dict, reference_points: List[Dict],
                     accuracy_data: Dict, output_dir: str = "."):
        """Сохранение результатов в различных форматах"""

        print(f"\n💾 Сохранение результатов...")

        # 1. JSON с полными данными
        result = {
            'metadata': {
                'version': '2.0.1',  # Обновлённая версия
                'converted_at': datetime.now().isoformat(),
                'total_corners': len(geo_corners),
                'reference_points_used': len(reference_points)
            },
            'reference_points': reference_points,
            'transformation': {
                'scale_x': transform_data['scale_x'],
                'scale_y': transform_data['scale_y'],
                'rotation': transform_data['rotation'],
                'center_lat': transform_data['center_lat'],
                'center_lon': transform_data['center_lon'],
                'validation': transform_data['validation_errors']
            },
            'accuracy': accuracy_data,
            'corners': geo_corners,
            'properties': properties
        }

        json_path = os.path.join(output_dir, 'geo_coordinates_v2.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"✓ JSON: {json_path}")

        # 2. KML
        kml_path = os.path.join(output_dir, 'polygon_v2.kml')
        self.save_kml(geo_corners, properties, reference_points, kml_path)
        print(f"✓ KML: {kml_path}")

        # 3. GeoJSON
        geojson_path = os.path.join(output_dir, 'polygon_v2.geojson')
        self.save_geojson(geo_corners, properties, reference_points, geojson_path)
        print(f"✓ GeoJSON: {geojson_path}")

        # 4. Статистика
        stats_path = os.path.join(output_dir, 'statistics_v2.txt')
        self.save_statistics(geo_corners, properties, transform_data,
                             reference_points, accuracy_data, stats_path)
        print(f"✓ Статистика: {stats_path}")

        # 5. CSV с координатами (новый формат)
        csv_path = os.path.join(output_dir, 'coordinates_v2.csv')
        self.save_csv(geo_corners, reference_points, csv_path)
        print(f"✓ CSV: {csv_path}")

    def save_csv(self, geo_corners: List[Dict], reference_points: List[Dict], filepath: str):
        """Сохранение координат в CSV формате"""
        ref_numbers = {p['number'] for p in reference_points}
        
        with open(filepath, 'w', encoding='utf-8') as f:
            # Заголовок
            f.write("number,pixel_x,pixel_y,latitude,longitude,error_m,is_reference\n")
            
            # Данные
            for corner in geo_corners:
                is_ref = "YES" if corner['number'] in ref_numbers else "NO"
                f.write(f"{corner['number']},{corner['pixel']['x']},{corner['pixel']['y']},")
                f.write(f"{corner['geo']['lat']:.7f},{corner['geo']['lon']:.7f},")
                f.write(f"{corner.get('estimated_error_m', 0):.1f},{is_ref}\n")

    def save_kml(self, geo_corners: List[Dict], properties: Dict,
                 reference_points: List[Dict], filepath: str):
        """Сохранение в формате KML с выделением опорных точек"""

        kml_template = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Polygon with Reference Points</name>
    <description>Area: {area_km2:.3f} km² ({area_hectares:.2f} ha), Perimeter: {perimeter_km:.2f} km</description>

    <Style id="polygonStyle">
      <LineStyle>
        <color>ff0000ff</color>
        <width>3</width>
      </LineStyle>
      <PolyStyle>
        <color>7dff0000</color>
      </PolyStyle>
    </Style>

    <Style id="cornerStyle">
      <IconStyle>
        <scale>0.6</scale>
        <Icon>
          <href>http://maps.google.com/mapfiles/kml/pushpin/ylw-pushpin.png</href>
        </Icon>
      </IconStyle>
    </Style>

    <Style id="referenceStyle">
      <IconStyle>
        <scale>1.0</scale>
        <Icon>
          <href>http://maps.google.com/mapfiles/kml/pushpin/red-pushpin.png</href>
        </Icon>
      </IconStyle>
    </Style>

    <Folder>
      <name>Polygon</name>
      <Placemark>
        <name>Converted Polygon</name>
        <styleUrl>#polygonStyle</styleUrl>
        <Polygon>
          <outerBoundaryIs>
            <LinearRing>
              <coordinates>
{polygon_coords}
              </coordinates>
            </LinearRing>
          </outerBoundaryIs>
        </Polygon>
      </Placemark>
    </Folder>

    <Folder>
      <name>Reference Points</name>
{reference_placemarks}
    </Folder>

    <Folder>
      <name>All Corners</name>
{corner_placemarks}
    </Folder>
  </Document>
</kml>"""

        # Координаты полигона
        polygon_coords = ""
        for corner in geo_corners:
            polygon_coords += f"                {corner['geo']['lon']},{corner['geo']['lat']},0\n"
        # Замыкаем полигон
        polygon_coords += f"                {geo_corners[0]['geo']['lon']},{geo_corners[0]['geo']['lat']},0"

        # Опорные точки
        ref_numbers = {p['number'] for p in reference_points}
        reference_placemarks = ""
        for ref in reference_points:
            reference_placemarks += f"""      <Placemark>
        <name>Reference #{ref['number']}</name>
        <description>REFERENCE POINT\nLat: {ref['geo']['lat']:.7f}\nLon: {ref['geo']['lon']:.7f}</description>
        <styleUrl>#referenceStyle</styleUrl>
        <Point>
          <coordinates>{ref['geo']['lon']},{ref['geo']['lat']},0</coordinates>
        </Point>
      </Placemark>\n"""

        # Все углы
        corner_placemarks = ""
        for corner in geo_corners:
            if corner['number'] not in ref_numbers:
                error_text = f"\nEst. error: ±{corner.get('estimated_error_m', 0):.1f}m" if 'estimated_error_m' in corner else ""
                corner_placemarks += f"""      <Placemark>
        <name>Corner #{corner['number']}</name>
        <description>Lat: {corner['geo']['lat']:.7f}\nLon: {corner['geo']['lon']:.7f}{error_text}</description>
        <styleUrl>#cornerStyle</styleUrl>
        <Point>
          <coordinates>{corner['geo']['lon']},{corner['geo']['lat']},0</coordinates>
        </Point>
      </Placemark>\n"""

        kml_content = kml_template.format(
            area_km2=properties['area_km2'],
            area_hectares=properties['area_hectares'],
            perimeter_km=properties['perimeter_km'],
            polygon_coords=polygon_coords,
            reference_placemarks=reference_placemarks,
            corner_placemarks=corner_placemarks
        )

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(kml_content)

    def save_geojson(self, geo_corners: List[Dict], properties: Dict,
                     reference_points: List[Dict], filepath: str):
        """Сохранение в формате GeoJSON"""

        # Координаты полигона
        coordinates = [[c['geo']['lon'], c['geo']['lat']] for c in geo_corners]
        coordinates.append([geo_corners[0]['geo']['lon'], geo_corners[0]['geo']['lat']])

        features = []

        # Полигон
        features.append({
            "type": "Feature",
            "properties": {
                "name": "Converted Polygon",
                "area_km2": properties['area_km2'],
                "area_hectares": properties['area_hectares'],
                "perimeter_km": properties['perimeter_km'],
                "fill": "#ff0000",
                "fill-opacity": 0.3,
                "stroke": "#0000ff",
                "stroke-width": 3
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [coordinates]
            }
        })

        # Опорные точки
        ref_numbers = {p['number'] for p in reference_points}
        for ref in reference_points:
            features.append({
                "type": "Feature",
                "properties": {
                    "type": "reference",
                    "number": ref['number'],
                    "marker-color": "#ff0000",
                    "marker-size": "large",
                    "marker-symbol": "star"
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [ref['geo']['lon'], ref['geo']['lat']]
                }
            })

        # Остальные углы
        for corner in geo_corners:
            if corner['number'] not in ref_numbers:
                features.append({
                    "type": "Feature",
                    "properties": {
                        "type": "corner",
                        "number": corner['number'],
                        "estimated_error_m": corner.get('estimated_error_m', 0),
                        "marker-color": "#ffff00",
                        "marker-size": "small"
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [corner['geo']['lon'], corner['geo']['lat']]
                    }
                })

        geojson = {
            "type": "FeatureCollection",
            "features": features
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(geojson, f, indent=2)

    def save_statistics(self, geo_corners: List[Dict], properties: Dict,
                        transform_data: Dict, reference_points: List[Dict],
                        accuracy_data: Dict, filepath: str):
        """Сохранение подробной статистики"""

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("СТАТИСТИКА ПРЕОБРАЗОВАНИЯ КООРДИНАТ v2.0.1\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # Опорные точки
            f.write("ОПОРНЫЕ ТОЧКИ (3 точки для триангуляции):\n")
            f.write("-" * 40 + "\n")
            for i, ref in enumerate(reference_points, 1):
                f.write(f"{i}. Угол #{ref['number']}:\n")
                f.write(f"   Пиксели: ({ref['pixel']['x']}, {ref['pixel']['y']})\n")
                f.write(f"   Координаты: {ref['geo']['lat']:.7f}°, {ref['geo']['lon']:.7f}°\n")

            # Параметры преобразования
            f.write("\nПАРАМЕТРЫ ПРЕОБРАЗОВАНИЯ:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Масштаб X: {transform_data['scale_x']:.2f} м/пиксель\n")
            f.write(f"Масштаб Y: {transform_data['scale_y']:.2f} м/пиксель\n")
            f.write(f"Средний масштаб: {accuracy_data.get('avg_scale_m_per_px', 0):.2f} м/пиксель\n")
            f.write(f"Поворот: {transform_data['rotation']:.2f}°\n")
            f.write(f"Центр проекции: {transform_data['center_lat']:.7f}°, {transform_data['center_lon']:.7f}°\n")

            # Валидация
            f.write("\nВАЛИДАЦИЯ ТОЧНОСТИ:\n")
            f.write("-" * 40 + "\n")
            val_errors = transform_data['validation_errors']
            f.write(f"Качество: {val_errors['quality'].upper()}\n")
            f.write(f"Средняя ошибка опорных точек: {val_errors['mean_error']:.2f} м\n")
            f.write(f"Максимальная ошибка: {val_errors['max_error']:.2f} м\n")
            if val_errors['scale_mean'] > 1e-12:
                f.write(f"Разброс масштаба: {val_errors['scale_std'] / val_errors['scale_mean'] * 100:.2f}%\n")
            else:
                f.write("Разброс масштаба: N/A (средний масштаб ≈ 0)\n")

            # Проверка расстояний между опорными точками
            f.write("\nПРОВЕРКА РАССТОЯНИЙ:\n")
            f.write("-" * 40 + "\n")
            for i in range(len(reference_points)):
                for j in range(i + 1, len(reference_points)):
                    p1 = reference_points[i]
                    p2 = reference_points[j]
                    dist = self.haversine_distance(
                        p1['geo']['lat'], p1['geo']['lon'],
                        p2['geo']['lat'], p2['geo']['lon']
                    )
                    f.write(f"Точка #{p1['number']} → #{p2['number']}: {dist:.2f} м\n")

            # Оценка точности
            f.write("\nОЦЕНКА ТОЧНОСТИ ПРЕОБРАЗОВАНИЯ:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Средняя погрешность: ±{accuracy_data['mean_error_m']:.2f} м\n")
            f.write(f"Минимальная погрешность: ±{accuracy_data['min_error_m']:.2f} м\n")
            f.write(f"Максимальная погрешность: ±{accuracy_data['max_error_m']:.2f} м\n")

            # Свойства полигона
            f.write("\nСВОЙСТВА ПОЛИГОНА:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Количество углов: {len(geo_corners)}\n")
            f.write(f"Площадь: {properties['area_km2']:.3f} км² ({properties['area_hectares']:.2f} га, {properties['area_m2']:.0f} м²)\n")
            f.write(f"Периметр: {properties['perimeter_km']:.2f} км ({properties['perimeter_m']:.0f} м)\n")
            f.write(f"Центр: {properties['center']['lat']:.7f}°, {properties['center']['lon']:.7f}°\n")
            f.write(f"Размеры: {properties['bounds']['width_m']:.0f} × {properties['bounds']['height_m']:.0f} м\n")
            f.write(f"Границы:\n")
            f.write(f"  Север: {properties['bounds']['max_lat']:.7f}°\n")
            f.write(f"  Юг: {properties['bounds']['min_lat']:.7f}°\n")
            f.write(f"  Восток: {properties['bounds']['max_lon']:.7f}°\n")
            f.write(f"  Запад: {properties['bounds']['min_lon']:.7f}°\n")

            # Все углы с оценкой погрешности
            f.write("\nВСЕ УГЛЫ ПОЛИГОНА:\n")
            f.write("-" * 40 + "\n")
            f.write("№\tШирота\t\tДолгота\t\tПогрешность\n")
            f.write("-" * 60 + "\n")

            ref_numbers = {p['number'] for p in reference_points}
            for corner in geo_corners:
                ref_marker = " [REF]" if corner['number'] in ref_numbers else ""
                f.write(f"{corner['number']}\t")
                f.write(f"{corner['geo']['lat']:.7f}\t")
                f.write(f"{corner['geo']['lon']:.7f}\t")
                f.write(f"±{corner.get('estimated_error_m', 0):.1f}м{ref_marker}\n")

            # Координаты для копирования
            f.write("\nКООРДИНАТЫ ДЛЯ КОПИРОВАНИЯ:\n")
            f.write("-" * 40 + "\n")
            f.write("Формат: широта,долгота\n\n")
            for corner in geo_corners:
                f.write(f"{corner['geo']['lat']:.7f},{corner['geo']['lon']:.7f}\n")

            # Координаты для Google Maps
            f.write("\nКООРДИНАТЫ ДЛЯ GOOGLE MAPS:\n")
            f.write("-" * 40 + "\n")
            f.write("(можно вставить в поиск Google Maps)\n\n")
            for corner in geo_corners[:5]:  # Первые 5 точек для примера
                f.write(f"{corner['geo']['lat']:.7f}, {corner['geo']['lon']:.7f}\n")
            if len(geo_corners) > 5:
                f.write("...\n")

            f.write("\n" + "=" * 80 + "\n")


def main():
    """Главная функция"""

    parser = argparse.ArgumentParser(
        description='Конвертер координат v2.0.1 - триангуляция по 3 опорным точкам',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:

  # Базовое использование с 3 опорными точками:
  python geo_converter_v2.py --corners polygon_corners.json \
    --reference-corners 15,30,45 \
    --reference-coords "55.9833,37.6103;55.9845,37.6115;55.9820,37.6090"

  # С указанием выходной директории:
  python geo_converter_v2.py --corners data/corners.json \
    --reference-corners 1,25,50 \
    --reference-coords "55.7558,37.6173;55.7500,37.6200;55.7600,37.6100" \
    --output results/

  # Реальный пример для участка 50:12:0080109:86:
  python geo_converter_v2.py --corners polygon_corners.json \
    --reference-corners 27,34,1 \
    --reference-coords "55.9814277,37.6111216;55.9833219,37.6102896;55.9838622,37.6032124"

Формат координат:
  - Координаты в формате "широта,долгота" (десятичные градусы)
  - Разделитель между точками - точка с запятой (;)
  - Номера углов начинаются с 1

Рекомендации:
  - Выбирайте опорные точки максимально далеко друг от друга
  - Точки должны образовывать треугольник (не на одной линии)
  - Используйте углы с точно известными координатами
  - Проверяйте статистику валидации после преобразования

Выходные файлы:
  - geo_coordinates_v2.json - полные данные с метаинформацией
  - polygon_v2.kml - для Google Earth (опорные точки красным)
  - polygon_v2.geojson - для ГИС систем
  - statistics_v2.txt - подробная статистика
  - coordinates_v2.csv - таблица координат
        """
    )

    parser.add_argument('--corners', '-c', required=True,
                        help='Путь к JSON файлу с углами полигона')

    parser.add_argument('--reference-corners', '-rc', required=True,
                        help='Номера опорных углов через запятую (например: 15,30,45)')

    parser.add_argument('--reference-coords', '-rg', required=True,
                        help='Географические координаты опорных точек (например: "lat1,lon1;lat2,lon2;lat3,lon3")')

    parser.add_argument('--output', '-o', default='.',
                        help='Директория для сохранения результатов (по умолчанию: текущая)')

    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Подробный вывод информации')

    args = parser.parse_args()

    try:
        # Парсинг аргументов
        corner_numbers = [int(x.strip()) for x in args.reference_corners.split(',')]
        coord_pairs = args.reference_coords.replace('"', '').split(';')
        corner_coords = []
        for pair in coord_pairs:
            parts = pair.strip().split(',')
            if len(parts) != 2:
                raise ValueError(f"Неверный формат координат: {pair}")
            lat, lon = map(float, parts)
            corner_coords.append((lat, lon))

        # Проверка количества точек
        if len(corner_numbers) != 3:
            raise ValueError(f"Необходимо указать ровно 3 опорные точки! Получено: {len(corner_numbers)}")
        if len(corner_coords) != 3:
            raise ValueError(f"Необходимо указать координаты для 3 точек! Получено: {len(corner_coords)}")

        # Создание конвертера
        converter = GeoConverterV2()

        print("\n" + "=" * 60)
        print("   КОНВЕРТЕР КООРДИНАТ v2.0.1")
        print("   Триангуляция по 3 опорным точкам")
        print("=" * 60)

        # Загрузка данных
        data = converter.load_corners(args.corners)
        all_corners = data['polygon']['corners']

        # Подготовка опорных точек
        reference_points = converter.parse_reference_points(
            corner_numbers, corner_coords, all_corners
        )

        # Вычисление параметров преобразования
        transform_data = converter.calculate_transformation_matrix(reference_points)

        # Преобразование всех углов
        geo_corners = converter.transform_all_corners(all_corners, transform_data)

        # Оценка точности
        accuracy_data = converter.estimate_accuracy(geo_corners, reference_points, transform_data)

        # Вычисление свойств полигона
        properties = converter.calculate_polygon_properties(geo_corners)

        # Создание выходной директории
        os.makedirs(args.output, exist_ok=True)

        # Сохранение результатов
        converter.save_results(
            geo_corners, properties, transform_data,
            reference_points, accuracy_data, args.output
        )

        print("\n" + "=" * 60)
        print("✅ ПРЕОБРАЗОВАНИЕ УСПЕШНО ЗАВЕРШЕНО!")
        print("=" * 60)

        # Итоговая информация
        print(f"\n📊 Итоговая статистика:")
        print(f"  • Обработано углов: {len(geo_corners)}")
        print(f"  • Площадь полигона: {properties['area_km2']:.3f} км² ({properties['area_hectares']:.2f} га)")
        print(f"  • Периметр: {properties['perimeter_km']:.2f} км")
        print(f"  • Средняя погрешность: ±{accuracy_data['mean_error_m']:.2f} м")
        print(f"  • Качество преобразования: {transform_data['validation_errors']['quality'].upper()}")

        print(f"\n📁 Файлы сохранены в: {os.path.abspath(args.output)}")
        print(f"  • geo_coordinates_v2.json - полные данные")
        print(f"  • polygon_v2.kml - для Google Earth")
        print(f"  • polygon_v2.geojson - для ГИС")
        print(f"  • statistics_v2.txt - подробная статистика")
        print(f"  • coordinates_v2.csv - таблица координат")

        if args.verbose:
            print(f"\n📍 Первые 3 координаты для проверки:")
            for i in range(min(3, len(geo_corners))):
                c = geo_corners[i]
                print(f"  #{c['number']}: {c['geo']['lat']:.7f}, {c['geo']['lon']:.7f}")

        return 0

    except FileNotFoundError as e:
        print(f"\n❌ Ошибка: Файл не найден - {e}")
        return 1
    except ValueError as e:
        print(f"\n❌ Ошибка: {e}")
        print("\nПроверьте формат команды:")
        print('  --reference-coords "lat1,lon1;lat2,lon2;lat3,lon3"')
        return 1
    except np.linalg.LinAlgError as e:
        print(f"\n❌ Ошибка вычисления: {e}")
        print("\nВозможные причины:")
        print("  - Опорные точки лежат на одной линии")
        print("  - Слишком близкие опорные точки")
        print("  - Неверные координаты")
        return 1
    except Exception as e:
        print(f"\n❌ Неожиданная ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())