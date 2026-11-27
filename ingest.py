
import os
import re
import hashlib
from pathlib import Path

# ============================================================
# 1. НАСТРОЙКИ ПРОЕКТА
# ============================================================

# Определяем папку, в которой находится сам файл ingest.py.
# Благодаря этому скрипт не зависит от текущей папки в CMD.
BASE_DIR = Path(__file__).resolve().parent

# Папка с корпоративными регламентами.
DOCS_DIR = BASE_DIR / "docs"

# Папка, в которой будет храниться векторная база данных.
CHROMA_DIR = BASE_DIR / "chroma_db"

# Папка для хранения скачанной модели.
# Если проект находится на диске F, модель тоже будет на F.
os.environ["HF_HOME"] = str(BASE_DIR / "model_cache")

# Импортируем сторонние библиотеки после настройки кеша.
os.environ["HF_HUB_CACHE"] = str(BASE_DIR / "model_cache" / "hub")

os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE_DIR / "model_cache" / "hub")

import chromadb
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Название коллекции внутри ChromaDB.
COLLECTION_NAME = "regulations"

# Модель для преобразования текста в векторы.
# Поддерживает русский язык и работает без API-ключа.
MODEL_NAME = "intfloat/multilingual-e5-small"

# Максимальный размер фрагмента в токенах.
# Оставляем запас относительно ограничения модели.
MAX_TOKENS = 320

# Количество повторяющихся токенов между частями
# одного длинного пункта.
OVERLAP_TOKENS = 50

# Количество фрагментов, обрабатываемых за один раз.
# При нехватке оперативной памяти можно уменьшить до 4.
BATCH_SIZE = 16

# Регулярное выражение для поиска номеров пунктов.
# Например: 1. или 1.2. или 5.1.3.1.
POINT_PATTERN = re.compile(
    r"^(\d+(?:\.\d+)*)\.\s+"
)


# ============================================================
# 2. ЧТЕНИЕ ДОКУМЕНТОВ WORD
# ============================================================

def read_docx(file_path):
    """
    Читает DOCX-файл.

    Извлекает обычные абзацы и таблицы
    в порядке их расположения в документе.

    Возвращает список текстовых блоков.
    """

    document = Document(str(file_path))
    blocks = []

    # Перебираем элементы документа в исходном порядке.
    # Это важно: таблица должна оставаться рядом с тем
    # пунктом регламента, к которому она относится.
    for element in document.element.body.iterchildren():

        # Обычный текстовый абзац.
        if element.tag.endswith("}p"):

            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()

            if text:
                blocks.append({
                    "text": text,
                    "page": 0
                })

        # Таблица внутри документа.
        elif element.tag.endswith("}tbl"):

            table = Table(element, document)

            if not table.rows:
                continue

            # Первую строку используем как заголовки столбцов.
            headers = [
                cell.text.strip()
                for cell in table.rows[0].cells
            ]

            table_lines = [
                "Таблица:",
                "Столбцы: " + " | ".join(headers)
            ]

            # Читаем остальные строки таблицы.
            for row in table.rows[1:]:

                row_values = []

                for index, cell in enumerate(row.cells):

                    value = cell.text.strip()

                    if not value:
                        continue

                    # Сохраняем связь значения с заголовком.
                    # Например:
                    # Обязательно: Проект договора с заказчиком
                    if index < len(headers):
                        header = headers[index]
                    else:
                        header = f"Столбец {index + 1}"

                    row_values.append(
                        f"{header}: {value}"
                    )

                if row_values:
                    table_lines.append(
                        " | ".join(row_values)
                    )

            blocks.append({
                "text": "\n".join(table_lines),
                "page": 0
            })

    # Для DOCX не определяем номера страниц.
    # Word может менять пагинацию в зависимости
    # от настроек отображения и печати.
    # Поэтому page = 0 означает, что страница неизвестна.

    return blocks


# ============================================================
# 3. ЧТЕНИЕ PDF-ДОКУМЕНТОВ
# ============================================================

def read_pdf(file_path):
    """
    Извлекает текст из PDF-файла.

    Сохраняет номер страницы для каждого блока текста.

    Важно: функция работает с текстовыми PDF.
    Для отсканированных документов потребуется OCR.
    """

    reader = PdfReader(str(file_path))
    blocks = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if not text.strip():

            print(
                f"  Предупреждение: страница "
                f"{page_number} не содержит текста."
            )

            continue

        # Разделяем текст на строки, чтобы затем
        # обнаружить номера пунктов регламента.
        for line in text.splitlines():

            line = line.strip()

            if line:
                blocks.append({
                    "text": line,
                    "page": page_number
                })

    return blocks


# ============================================================
# 4. РАЗБИЕНИЕ ДОКУМЕНТА НА ПУНКТЫ
# ============================================================

def split_into_points(blocks, source):
    """
    Разбивает документ по нумерованным пунктам.

    Ненумерованные абзацы, списки и таблицы
    присоединяются к предыдущему пункту.

    Это помогает не потерять условия и исключения.
    """

    points = []

    current_lines = []
    current_point = "Без номера"
    current_section = "Введение"
    current_heading = ""
    current_page = 0
    current_page_end = 0

    def save_current_point():
        """
        Сохраняет накопленный текст текущего пункта.
        """

        if not current_lines:
            return

        text = "\n".join(current_lines).strip()

        if text:

            points.append({
                "text": text,
                "source": source,
                "section": current_section,
                "section_title": current_heading,
                "point": current_point,
                "page": current_page,
                "page_end": current_page_end
            })

    for block in blocks:

        text = block["text"]
        page = block["page"]

        # Проверяем, начинается ли блок с номера пункта.
        match = POINT_PATTERN.match(text)

        if match:

            # Перед началом нового пункта
            # сохраняем предыдущий.
            save_current_point()

            current_point = match.group(1)

            # Если номер состоит только из одного числа,
            # например "2.", считаем его началом раздела.
            if "." not in current_point:

                current_section = current_point
                current_heading = text

            current_lines = [text]
            current_page = page
            current_page_end = page

        else:

            # Списки, таблицы и дополнительные абзацы
            # относятся к текущему пункту.
            if not current_lines:
                current_page = page

            current_lines.append(text)
            current_page_end = page

    # Не забываем сохранить последний пункт документа.
    save_current_point()

    return points


# ============================================================
# 5. ОБРАБОТКА СЛИШКОМ ДЛИННЫХ ПУНКТОВ
# ============================================================

def split_long_text(text, tokenizer):
    """
    Разделяет длинный текст на части по токенам.

    Использует позиции токенов в исходной строке,
    чтобы сохранить оригинальный текст документа,
    а не восстанавливать его из токенов.
    """

    encoding = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    offsets = encoding["offset_mapping"]

    # Короткий пункт сохраняем целиком.
    if len(offsets) <= MAX_TOKENS:
        return [text]

    parts = []

    start = 0

    while start < len(offsets):

        end = min(
            start + MAX_TOKENS,
            len(offsets)
        )

        # Определяем позиции начала и конца
        # фрагмента в оригинальном тексте.
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        part = text[char_start:char_end]

        if part.strip():
            parts.append(part)

        if end == len(offsets):
            break

        # Соседние части немного перекрываются,
        # чтобы не терять смысл на границе фрагментов.
        start = end - OVERLAP_TOKENS

    return parts


# ============================================================
# 6. СОЗДАНИЕ ФРАГМЕНТОВ ДЛЯ БАЗЫ ДАННЫХ
# ============================================================

def create_chunks(points, tokenizer):
    """
    Подготавливает фрагменты текста и их метаданные.

    Метаданные — это дополнительная информация,
    которая позволяет определить источник ответа.
    """

    chunks = []

    for point in points:

        parts = split_long_text(
            point["text"],
            tokenizer
        )

        for part_number, part in enumerate(
            parts,
            start=1
        ):

            # Формируем уникальный идентификатор фрагмента.
            # Он зависит от документа, пункта и текста.
            raw_id = (
                f"{point['source']}|"
                f"{point['point']}|"
                f"{point['page']}|"
                f"{part_number}|"
                f"{part}"
            )

            chunk_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()

            chunks.append({
                "id": chunk_id,

                # Исходный текст сохраняем без пересказа.
                "text": part,

                "metadata": {
                    "source": point["source"],
                    "section": point["section"],
                    "section_title": point["section_title"],
                    "point": point["point"],
                    "page": point["page"],
                    "page_end": point["page_end"],
                    "part": part_number,
                    "source_type": "regulation"
                }
            })

    return chunks


# ============================================================
# 7. ЗАГРУЗКА ВСЕХ РЕГЛАМЕНТОВ
# ============================================================

def load_documents(tokenizer):
    """
    Находит все PDF и DOCX в папке docs,
    читает их и формирует текстовые фрагменты.
    """

    if not DOCS_DIR.exists():

        raise FileNotFoundError(
            f"Папка с документами не найдена: {DOCS_DIR}"
        )

    files = sorted([
        file
        for file in DOCS_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".docx", ".pdf"]
        and not file.name.startswith("~$")
    ])

    # Файлы, начинающиеся с ~$,
    # являются временными файлами Word.
    # Их обрабатывать не нужно.

    if not files:

        raise ValueError(
            "В папке docs нет файлов PDF или DOCX."
        )

    print(f"\nНайдено документов: {len(files)}")

    all_chunks = []

    for file_path in files:

        print(f"\nОбработка: {file_path.name}")

        if file_path.suffix.lower() == ".docx":

            blocks = read_docx(file_path)

        else:

            blocks = read_pdf(file_path)

        if not blocks:

            raise ValueError(
                f"Не удалось извлечь текст: "
                f"{file_path.name}"
            )

        points = split_into_points(
            blocks,
            file_path.name
        )

        chunks = create_chunks(
            points,
            tokenizer
        )

        print(f"  Текстовых блоков: {len(blocks)}")
        print(f"  Пунктов: {len(points)}")
        print(f"  Фрагментов: {len(chunks)}")

        all_chunks.extend(chunks)

    # Убираем возможные полностью одинаковые фрагменты
    # с одинаковыми идентификаторами.
    unique_chunks = {
        chunk["id"]: chunk
        for chunk in all_chunks
    }

    return list(unique_chunks.values())


# ============================================================
# 8. СОЗДАНИЕ ВЕКТОРОВ И ЗАПИСЬ В CHROMADB
# ============================================================

def save_to_chroma(chunks, model):
    """
    Преобразует текстовые фрагменты в векторы
    и сохраняет их в локальную базу ChromaDB.
    """

    if not chunks:

        raise ValueError(
            "Нет фрагментов для сохранения."
        )

    # PersistentClient сохраняет данные на диск.
    # После закрытия программы база не исчезнет.
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Создаём коллекцию, если её ещё нет.
    # Косинусное расстояние используется для поиска
    # семантически похожих фрагментов.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL_NAME
        }
    )

    # Проверяем, что база использует нужную модель.
    # Нельзя смешивать в одной коллекции векторы,
    # созданные разными моделями.
    if collection.metadata.get(
        "embedding_model"
    ) != MODEL_NAME:

        raise ValueError(
            "База создана с другой моделью векторизации."
        )

    print("\nСоздание векторов и запись в ChromaDB...")

    # Обрабатываем данные небольшими группами,
    # чтобы уменьшить нагрузку на оперативную память.
    for start in range(
        0,
        len(chunks),
        BATCH_SIZE
    ):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["text"]
            for chunk in batch
        ]

        # Для модели E5 необходимо добавлять
        # префикс passage: к индексируемым текстам.
        #
        # Название документа и раздел добавляем
        # для более точного поиска по подразделениям.
        #
        # В самой базе сохраняется исходный текст,
        # а не текст с техническим префиксом.
        embedding_texts = [
            (
                "passage: "
                + chunk["metadata"]["source"]
                + "\n"
                + chunk["metadata"]["section_title"]
                + "\n"
                + chunk["text"]
            )
            for chunk in batch
        ]

        # Создаём числовые векторы.
        embeddings = model.encode(
            embedding_texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

        # upsert добавляет новые записи
        # или обновляет уже существующие.
        # Повторный запуск не создаёт дубликаты
        # с одинаковыми идентификаторами.
        collection.upsert(
            ids=[
                chunk["id"]
                for chunk in batch
            ],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                chunk["metadata"]
                for chunk in batch
            ]
        )

        processed = min(
            start + BATCH_SIZE,
            len(chunks)
        )

        print(
            f"  Обработано: "
            f"{processed}/{len(chunks)}"
        )

    # Удаляем устаревшие фрагменты регламентов.
    # Например, если документ был изменён или удалён.
    #
    # Подтверждённые ответы службы качества,
    # которые добавим позже, не затрагиваются.
    existing = collection.get(
        where={"source_type": "regulation"},
        include=[]
    )

    actual_ids = {
        chunk["id"]
        for chunk in chunks
    }

    obsolete_ids = [
        item_id
        for item_id in existing["ids"]
        if item_id not in actual_ids
    ]

    for start in range(
        0,
        len(obsolete_ids),
        500
    ):

        collection.delete(
            ids=obsolete_ids[start:start + 500]
        )

    print("\nБаза знаний успешно сохранена.")
    print(f"Путь к базе: {CHROMA_DIR}")
    print(f"Всего записей в базе: {collection.count()}")

    return collection


# ============================================================
# 9. ПРОВЕРКА РАБОТЫ ПОИСКА
# ============================================================

def test_search(collection, model):
    """
    Выполняет тестовый поиск по базе.

    На данном этапе языковая модель не используется.
    Мы проверяем только качество поиска документов.
    """

    question = (
        "В какой срок координатор департамента "
        "назначает руководителя проекта в Дирекции ИБ "
        "при наличии полной информации?"
    )

    print("\n" + "=" * 60)
    print("ТЕСТОВЫЙ ПОИСК")
    print("=" * 60)

    print(f"\nВопрос: {question}")

    # Для поискового запроса модель E5 требует
    # использовать префикс query:
    #
    # В agent.py необходимо будет применять
    # ту же модель и тот же префикс.
    question_embedding = model.encode(
        ["query: " + question],
        normalize_embeddings=True,
        show_progress_bar=False
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=min(3, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    for index, text in enumerate(
        results["documents"][0]
    ):

        metadata = results["metadatas"][0][index]
        distance = results["distances"][0][index]

        print(f"\nРезультат №{index + 1}")

        print(
            f"Документ: {metadata['source']}"
        )

        print(
            f"Раздел: {metadata['section_title']}"
        )

        print(
            f"Пункт: {metadata['point']}"
        )

        if metadata["page"] > 0:

            print(
                f"Страница: {metadata['page']}"
            )

        print(
            f"Косинусное расстояние: {distance:.4f}"
        )

        print(f"Текст:\n{text}")

        print("-" * 60)


# ============================================================
# 10. ОСНОВНАЯ ФУНКЦИЯ ПРОГРАММЫ
# ============================================================

def main():

    print("=" * 60)
    print("ИИКУЗНИЦА — ПОДГОТОВКА БАЗЫ ЗНАНИЙ")
    print("=" * 60)

    print(f"\nПапка проекта: {BASE_DIR}")
    print(f"Папка документов: {DOCS_DIR}")

    # Проверяем наличие папки до скачивания модели.
    if not DOCS_DIR.exists():

        raise FileNotFoundError(
            f"Создайте папку: {DOCS_DIR}"
        )

    print("\nЗагрузка модели векторизации...")

    # При первом запуске модель скачивается из интернета.
    # Это может занять несколько минут.
    #
    # device="cpu" означает использование процессора.
    # Наличие видеокарты не требуется.
    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    print("Модель успешно загружена.")

    # Читаем документы и формируем фрагменты.
    chunks = load_documents(model.tokenizer)

    print(f"\nВсего подготовлено фрагментов: {len(chunks)}")

    # Создаём векторную базу.
    collection = save_to_chroma(chunks, model)

    # Проверяем, что поиск по базе работает.
    test_search(collection, model)

    print("\nШАГ 1 УСПЕШНО ЗАВЕРШЁН!")


# Этот блок запускает main() только тогда,
# когда мы запускаем файл ingest.py напрямую.
#
# Позже мы сможем импортировать функции и настройки
# из этого файла в agent.py без повторной индексации.
if __name__ == "__main__":
    main()
