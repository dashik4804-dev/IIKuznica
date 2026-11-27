
"""
reranker.py

Модуль повторного ранжирования фрагментов
корпоративной базы знаний.

Модель: BAAI/bge-reranker-v2-m3.
Лицензия: Apache 2.0.

Модель работает локально и не требует API.
"""

import os
import time
from pathlib import Path
from threading import Lock

from sentence_transformers import CrossEncoder


# Корневая папка проекта
BASE_DIR = Path(__file__).resolve().parent


# Путь к локальной модели
DEFAULT_MODEL_PATH = (
    BASE_DIR / "models" / "bge-reranker-v2-m3"
)


class Int8CrossEncoder:
    """ONNX Runtime: заранее квантизированная модель, только CPU."""

    def __init__(self, model_path, max_length):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        path = Path(os.getenv("RERANKER_INT8_PATH", str(model_path / "onnx-int8")))
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("RERANKER_THREADS", "2"))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path / "model.int8.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.max_length = max_length

    def predict(self, pairs, batch_size=1, show_progress_bar=False):
        import numpy as np
        scores = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            encoded = self.tokenizer([p[0] for p in batch], [p[1] for p in batch],
                                     padding=True, truncation=True, max_length=self.max_length,
                                     return_tensors="np")
            logits = self.session.run(["logits"], {k: v for k, v in encoded.items() if k in self.inputs})[0]
            if logits.shape != (len(batch), 1):
                raise ValueError(f"Неожиданная форма logits: {logits.shape}")
            # CrossEncoder для одного выхода обычно применяет sigmoid.
            scores.extend((1 / (1 + np.exp(-np.clip(logits[:, 0], -80, 80)))).tolist())
        return scores


class LocalReranker:
    """
    Повторное ранжирование найденных фрагментов
    с помощью локальной модели CrossEncoder.
    """

    def __init__(
        self,
        model_path=None,
        device=None,
        batch_size=2,
        max_length=512
    ):
        self.model_path = Path(
            model_path or DEFAULT_MODEL_PATH
        )

        self.device = (
            device
            or os.getenv("RERANKER_DEVICE", "cpu")
        )

        self.mode = os.getenv("RERANKER_MODE", "FP32").upper()
        if self.mode not in {"FP32", "INT8"}:
            raise ValueError("RERANKER_MODE должен быть FP32 или INT8")
        self.batch_size = 1 if self.mode == "INT8" else batch_size
        self.max_length = max_length

        # Модель загружается при первом обращении
        self._model = None

        # Защита от одновременной загрузки модели
        self._lock = Lock()

    def _load_model(self):
        """
        Загружает модель только один раз.
        """

        with self._lock:

            if self._model is not None:
                return self._model

            if not self.model_path.is_dir():
                raise FileNotFoundError(
                    f"Модель не найдена: "
                    f"{self.model_path}"
                )

            print("\nЗагрузка локального Reranker...")

            start = time.perf_counter()

            if self.mode == "INT8":
                self._model = Int8CrossEncoder(self.model_path, self.max_length)
            else:
                self._model = CrossEncoder(
                    str(self.model_path),
                    device=self.device,
                    max_length=self.max_length,
                    local_files_only=True
                )

            elapsed = time.perf_counter() - start

            print(
                f"Reranker ({self.mode}) загружен за "
                f"{elapsed:.2f} сек."
            )

            return self._model

    @staticmethod
    def _get_fragment_text(fragment):
        """
        Формирует текст для оценки релевантности.

        Исходный текст фрагмента не изменяется.
        Заголовок и название документа используются
        только как дополнительный контекст.
        """

        metadata = fragment.get("metadata") or {}

        if not isinstance(metadata, dict):
            metadata = {}

        document = (
            fragment.get("document")
            or fragment.get("source")
            or metadata.get("source")
            or ""
        )

        section = (
            fragment.get("section_title")
            or fragment.get("section")
            or metadata.get("section_title")
            or ""
        )

        point = (
            fragment.get("point")
            or metadata.get("point")
            or ""
        )

        text = (
            fragment.get("text")
            or fragment.get("content")
            or ""
        )

        parts = []

        if document:
            parts.append(f"Документ: {document}")

        if section:
            parts.append(f"Раздел: {section}")

        if point:
            parts.append(f"Пункт: {point}")

        if text:
            parts.append(str(text))

        return "\n".join(parts)

    def rerank(
        self,
        question,
        fragments,
        top_k=None,
        cache=None
    ):
        """
        Повторно ранжирует найденные фрагменты.

        question:
            Вопрос пользователя.

        fragments:
            Список словарей с найденными фрагментами.

        top_k:
            Максимальное количество возвращаемых
            фрагментов. None — вернуть все.

        Возвращает новый список, отсортированный
        по убыванию релевантности.
        """

        if not fragments:
            return []

        # Копируем словари, чтобы не изменять
        # результаты первоначального поиска.
        original = [
            dict(fragment)
            for fragment in fragments
        ]

        try:
            model = self._load_model()

            print(
                f"\nReranking: "
                f"{len(original)} фрагментов"
            )

            start = time.perf_counter()

            # Формируем пары вопрос — фрагмент
            pairs = [
                (
                    question,
                    self._get_fragment_text(fragment)
                )
                for fragment in original
            ]

            # Получаем оценки релевантности
            cache = {} if cache is None else cache
            missing = list(dict.fromkeys(pair for pair in pairs if pair not in cache))
            print(f"Новых пар: {len(missing)}; из кеша: {len(pairs)-len(missing)}")
            if missing:
                with self._lock:
                    values = model.predict(missing, batch_size=self.batch_size,
                                           show_progress_bar=False)
                if len(values) != len(missing):
                    raise ValueError("Некорректное число оценок Reranker")
                cache.update(zip(missing, map(float, values)))
            scores = [cache[pair] for pair in pairs]

            # Сохраняем исходную позицию и новую оценку
            ranked = []

            for index, (fragment, score) in enumerate(
                zip(original, scores),
                start=1
            ):
                result = dict(fragment)

                result["original_rank"] = index
                result["reranker_score"] = float(score)

                ranked.append(result)

            # Сортируем по убыванию релевантности
            ranked.sort(
                key=lambda item: item["reranker_score"],
                reverse=True
            )

            # Сохраняем новые позиции
            for index, fragment in enumerate(
                ranked,
                start=1
            ):
                fragment["reranker_rank"] = index

            elapsed = time.perf_counter() - start

            print(
                f"Reranking завершён за "
                f"{elapsed:.2f} сек."
            )

            # Выводим первые 10 результатов
            print("\nНаиболее релевантные фрагменты:")

            for fragment in ranked[:10]:

                metadata = (
                    fragment.get("metadata") or {}
                )

                document = (
                    fragment.get("document")
                    or fragment.get("source")
                    or metadata.get("source")
                    or "Неизвестный документ"
                )

                point = (
                    fragment.get("point")
                    or metadata.get("point")
                    or "Без номера"
                )

                print(
                    f"  {fragment['reranker_rank']}. "
                    f"{document} | "
                    f"пункт {point} | "
                    f"score = "
                    f"{fragment['reranker_score']:.6f} | "
                    f"было: "
                    f"{fragment['original_rank']}"
                )

            if top_k is not None:
                return ranked[:top_k]

            return ranked

        except Exception as error:

            if self.mode == "INT8":
                # Не скрываем отказ INT8 при проверке качества.
                raise RuntimeError(f"INT8 Reranker не работает: {error}") from error

            # При ошибке основной поиск продолжает
            # работать без повторного ранжирования.
            print(f"\nОшибка Reranker: {error}")

            print(
                "Используются результаты "
                "первоначального поиска."
            )

            if top_k is not None:
                return original[:top_k]

            return original


# Единственный экземпляр Reranker для агента
_reranker = None
_instance_lock = Lock()


def get_reranker():
    """
    Возвращает единственный экземпляр Reranker.
    """

    global _reranker

    with _instance_lock:

        if _reranker is None:
            _reranker = LocalReranker()

        return _reranker
