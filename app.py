import json
import os
import random
from urllib.parse import quote_plus

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Настройки и константы
# ---------------------------------------------------------------------------
TOKEN = os.getenv("TMDB_TOKEN")                      # токен TMDB (Base)
LLM_KEY = os.getenv("GROQ_API_KEY")                   # ключ Groq (Challenge)
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

API_URL = "https://api.themoviedb.org/3/discover/movie"   # endpoint
POSTER_BASE = "https://image.tmdb.org/t/p/w500"
LLM_URL = "https://api.groq.com/openai/v1/chat/completions"

FAMILY = "👨‍👩‍👧 С семьёй"
COMPANIES = ["👤 Один / одна", "❤️ Вдвоём", FAMILY, "🎉 С друзьями"]

# Жанры TMDB: id -> название
GENRES = {
    28: "Боевик", 12: "Приключения", 16: "Мультфильм", 35: "Комедия",
    80: "Криминал", 99: "Документальный", 18: "Драма", 10751: "Семейный",
    14: "Фэнтези", 36: "История", 27: "Ужасы", 10402: "Музыка",
    9648: "Детектив", 10749: "Мелодрама", 878: "Фантастика",
    53: "Триллер", 10752: "Военный", 37: "Вестерн",
}

# Настроение -> список жанров (в TMDB они объединяются через "|" = ИЛИ)
MOODS = {
    "😂 Хочу посмеяться": [35],
    "😱 Хочу страшное": [27, 53],
    "❤️ Хочу романтику": [10749],
    "🚀 Хочу приключения": [12, 28],
    "🤯 Хочу подумать": [18, 9648, 878],
    "😌 Что-нибудь лёгкое": [35, 10751, 16],
    "🕵️ Хочу детектив": [9648, 80],          # <- своё настроение (личное изменение)
}

RUNTIME_OPTIONS = {
    "Любая": None,
    "Короткие (до 90 мин)": 90,
    "Средние (до 120 мин)": 120,
    "Длинные (до 180 мин)": 180,
}


def get_tmdb_token():
    """Токен из поля в боковой панели; если поле пустое — из .env."""
    return (st.session_state.get("tmdb_input") or "").strip() or TOKEN


def get_llm_model():
    return (st.session_state.get("model_input") or "").strip() or LLM_MODEL


def get_llm_key():
    """Ключ Groq из поля в боковой панели; если поле пустое — из .env."""
    return (st.session_state.get("llm_input") or "").strip() or LLM_KEY


# ---------------------------------------------------------------------------
# Работа с TMDB API
# ---------------------------------------------------------------------------
def get_movies(
    genres,
    company,
    min_rating,
    year_from,
    year_to=None,
    min_runtime=None,
    max_runtime=None,
    exclude_genres=None,
    count=3,
    page=1,
):
    """Отправляет запрос к TMDB discover/movie и возвращает (фильмы, сырой JSON)."""
    token = get_tmdb_token()
    if not token:
        raise ValueError(
            "Не найден TMDB token. Введи его в боковой панели слева или в файле .env"
        )

    genres = list(genres or [])
    exclude = set(exclude_genres or [])

    # Правило семейного просмотра: только семейные жанры, без ужасов и триллеров.
    if company == FAMILY:
        genres = [10751, 16]
        exclude |= {27, 53}

    headers = {
        "Authorization": f"Bearer {token}",
        "accept": "application/json",
    }

    params = {
        "language": "ru-RU",
        "sort_by": "popularity.desc",
        "include_adult": "false",
        "vote_average.gte": min_rating,
        "vote_count.gte": 200,
        "primary_release_date.gte": f"{year_from}-01-01",
        "page": page,
    }
    if genres:
        params["with_genres"] = "|".join(str(g) for g in genres)   # | = ИЛИ
    if exclude:
        params["without_genres"] = ",".join(str(g) for g in sorted(exclude))
    if year_to:
        params["primary_release_date.lte"] = f"{year_to}-12-31"
    if min_runtime:
        params["with_runtime.gte"] = min_runtime
    if max_runtime:
        params["with_runtime.lte"] = max_runtime

    response = requests.get(API_URL, headers=headers, params=params, timeout=10)
    response.raise_for_status()           # 401, 429 и т.д. -> исключение

    data = response.json()                # JSON -> словарь Python
    movies = data.get("results", [])
    random.shuffle(movies)

    return movies[:count], data


def safe_fetch(**kwargs):
    """Вызывает get_movies и красиво показывает ошибки. Возвращает (movies, raw) или None."""
    try:
        return get_movies(**kwargs)
    except requests.exceptions.HTTPError as error:
        status = error.response.status_code
        if status == 401:
            st.error("Ошибка 401. Проверь TMDB token (поле слева или файл .env).")
        elif status == 429:
            st.error("Ошибка 429. Слишком много запросов. Подожди немного и попробуй снова.")
        else:
            st.error(f"API вернул ошибку: {status}")
    except requests.exceptions.RequestException:
        st.error("Не удалось подключиться к API. Проверь интернет и попробуй ещё раз.")
    except Exception as error:
        st.error(f"Ошибка: {error}")
    return None


# ---------------------------------------------------------------------------
# PRO: «Почему этот фильм подходит?» (обычные правила, без ML)
# ---------------------------------------------------------------------------
def explain_match(movie, wanted_genres, min_rating, company):
    parts = []
    names = [GENRES[g] for g in movie.get("genre_ids", []) if g in wanted_genres]
    if names:
        parts.append("жанр: " + ", ".join(names))
    parts.append(f"рейтинг {movie.get('vote_average', 0):.1f} (не ниже {min_rating})")
    if company == FAMILY:
        parts.append("подходит для семейного просмотра")
    return "Почему подходит: " + "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# CHALLENGE: LLM -> фильтры -> проверка -> TMDB -> объяснение
# ---------------------------------------------------------------------------
GENRE_LIST = ", ".join(f"{k}: {v}" for k, v in GENRES.items())

PARSE_SYSTEM = f"""Ты превращаешь пожелание пользователя о фильме в фильтры для поиска.
Названия фильмов не придумывай и не называй.
Верни ТОЛЬКО JSON без пояснений и без ```:
{{"genres": [id жанров], "exclude_genres": [id жанров],
 "min_rating": число 0-10 или null, "year_from": год или null, "year_to": год или null,
 "min_runtime": минуты или null, "max_runtime": минуты или null,
 "family_friendly": true или false, "group_size": число или null,
 "comment": "одна короткая фраза: как ты понял запрос"}}
Допустимые жанры (id: название): {GENRE_LIST}
Правила: «смешное» -> жанр 35; «не детского» -> exclude_genres [16, 10751];
«с детьми / с семьёй» -> family_friendly true.
Если параметр не указан — null или пустой список."""

EXPLAIN_SYSTEM = (
    "Тебе дан запрос пользователя и список фильмов, которые реально вернул TMDB. "
    "Для каждого фильма напиши одно короткое предложение по-русски, почему он подходит запросу. "
    "Используй ТОЛЬКО данные из списка (название, год, рейтинг, описание). Ничего не выдумывай. "
    'Верни ТОЛЬКО JSON вида {"<id>": "текст"}.'
)


def call_llm(system, user_text, max_tokens=800):
    """Запрос к Groq. Формат API совместим с OpenAI chat/completions."""
    response = requests.post(
        LLM_URL,
        headers={
            "Authorization": f"Bearer {get_llm_key()}",
            "Content-Type": "application/json",
        },
        json={
            "model": get_llm_model(),
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
        },
        timeout=60,
    )
    response.raise_for_status()
    choices = response.json().get("choices", [])
    if not choices:
        raise ValueError("Пустой ответ от LLM")
    return choices[0]["message"].get("content") or ""


def extract_json(text):
    """Достаёт JSON-объект из ответа модели (на случай лишнего текста или ```)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("В ответе модели нет JSON")
    return json.loads(text[start:end + 1])


def to_number(value, low, high):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return max(low, min(high, number))


def clean_genres(values):
    result = []
    for value in values or []:
        try:
            genre_id = int(value)
        except (TypeError, ValueError):
            continue
        if genre_id in GENRES and genre_id not in result:
            result.append(genre_id)
    return result


def validate_filters(raw):
    """Проверка: LLM может ошибиться, поэтому всё приводим к допустимым значениям."""
    if not isinstance(raw, dict):
        raise ValueError("Фильтры должны быть объектом JSON")

    genres = clean_genres(raw.get("genres"))
    exclude = [g for g in clean_genres(raw.get("exclude_genres")) if g not in genres]

    rating = to_number(raw.get("min_rating"), 0, 9.5)
    year_from = to_number(raw.get("year_from"), 1900, 2027)
    year_to = to_number(raw.get("year_to"), 1900, 2027)
    min_rt = to_number(raw.get("min_runtime"), 30, 400)
    max_rt = to_number(raw.get("max_runtime"), 30, 400)
    group = to_number(raw.get("group_size"), 1, 100)

    return {
        "genres": genres,
        "exclude_genres": exclude,
        "min_rating": round(rating, 1) if rating is not None else 6.5,
        "year_from": int(year_from) if year_from else 1990,
        "year_to": int(year_to) if year_to else None,
        "min_runtime": int(min_rt) if min_rt else None,
        "max_runtime": int(max_rt) if max_rt else None,
        "family": bool(raw.get("family_friendly")),
        "group_size": int(group) if group else None,
        "comment": str(raw.get("comment") or "")[:200],
    }


def parse_query_with_llm(text):
    answer = call_llm(PARSE_SYSTEM, text, max_tokens=500)
    return validate_filters(extract_json(answer))


def explain_with_llm(user_text, movies):
    """LLM объясняет выбор ТОЛЬКО среди фильмов, которые вернул API."""
    compact = [
        {
            "id": m["id"],
            "title": m.get("title"),
            "year": (m.get("release_date") or "")[:4],
            "rating": m.get("vote_average"),
            "overview": (m.get("overview") or "")[:300],
        }
        for m in movies
    ]
    prompt = f"Запрос: {user_text}\n\nФильмы: {json.dumps(compact, ensure_ascii=False)}"
    answer = extract_json(call_llm(EXPLAIN_SYSTEM, prompt, max_tokens=900))

    valid_ids = {m["id"] for m in movies}
    reasons = {}
    for key, value in answer.items():
        try:
            movie_id = int(key)
        except (TypeError, ValueError):
            continue
        if movie_id in valid_ids:                 # защита от выдуманных id
            reasons[movie_id] = str(value)
    return reasons


# ---------------------------------------------------------------------------
# Интерфейс: карточки, избранное
# ---------------------------------------------------------------------------
def toggle_favorite(movie):
    favorites = st.session_state.favorites
    if movie["id"] in favorites:
        del favorites[movie["id"]]
    else:
        favorites[movie["id"]] = movie


def render_cards(movies, prefix, reasons=None):
    reasons = reasons or {}
    for start in range(0, len(movies), 3):
        row = movies[start:start + 3]
        columns = st.columns(3)
        for column, movie in zip(columns, row):
            with column:
                poster_path = movie.get("poster_path")
                if poster_path:                       # poster_path может быть None
                    st.image(POSTER_BASE + poster_path, width=250)

                title = movie.get("title", "Без названия")
                st.subheader(title)

                year = (movie.get("release_date") or "")[:4] or "—"
                st.write(f"⭐ {movie.get('vote_average', 0):.1f} · {year}")

                overview = movie.get("overview")
                st.write(overview if overview else "Описание отсутствует.")

                reason = reasons.get(movie["id"])
                if reason:
                    st.info(reason)

                trailer = "https://www.youtube.com/results?search_query=" + quote_plus(
                    f"{title} {year} трейлер"
                )
                page = f"https://www.themoviedb.org/movie/{movie['id']}"
                st.markdown(f"[🎞 Трейлер]({trailer}) · [📄 Страница на TMDB]({page})")

                is_fav = movie["id"] in st.session_state.favorites
                st.button(
                    "💔 Убрать из избранного" if is_fav else "⭐ В избранное",
                    key=f"{prefix}_fav_{movie['id']}",
                    on_click=toggle_favorite,
                    args=(movie,),
                )


st.set_page_config(page_title="MovieMatch", page_icon="🎬", layout="wide")
st.session_state.setdefault("favorites", {})
st.session_state.setdefault("res_filters", None)
st.session_state.setdefault("res_smart", None)

with st.sidebar:
    st.header("🔑 Ключи")
    st.caption(
        "Если файла .env нет, вставь ключи здесь. "
        "Они хранятся только в памяти этой сессии и нигде не сохраняются."
    )
    st.text_input("TMDB token (Read Access Token)", type="password", key="tmdb_input")
    st.text_input("Groq key (для умного поиска)", type="password", key="llm_input")
    st.text_input("Модель Groq", value=LLM_MODEL, key="model_input")
    st.write("TMDB:", "✅ есть" if get_tmdb_token() else "❌ нет")
    st.write("Groq:", "✅ есть" if get_llm_key() else "❌ нет")

st.title("🎬 MovieMatch")
st.write("Выбери настроение или просто опиши, что хочется посмотреть — фильмы придут из реального API.")

tab_filters, tab_smart, tab_favs = st.tabs(
    ["🎛 Подбор по фильтрам", "🧠 Умный поиск (AI)", "⭐ Избранное"]
)

# ------------------------------ Вкладка 1: Base + Pro ------------------------------
with tab_filters:
    mood = st.selectbox("Какое настроение?", list(MOODS.keys()))

    extra_genres = st.multiselect(
        "Дополнительные жанры (необязательно)",
        options=list(GENRES.keys()),
        format_func=lambda g: GENRES[g],
    )

    company = st.radio("С кем смотрим?", COMPANIES, horizontal=True)

    col_a, col_b = st.columns(2)
    with col_a:
        min_rating = st.slider("Минимальный рейтинг", 5.0, 9.0, 7.0, 0.1)
        year_from = st.number_input("Фильмы не старше года", 1980, 2026, 2010, 1)
    with col_b:
        runtime_label = st.selectbox("Длительность", list(RUNTIME_OPTIONS.keys()))
        count = st.slider("Сколько фильмов показать", 3, 9, 3)

    btn_a, btn_b = st.columns(2)
    find_clicked = btn_a.button("🎬 Подобрать фильмы", type="primary")
    surprise_clicked = btn_b.button("🎲 Удиви меня")

    if find_clicked:
        wanted = list(dict.fromkeys(MOODS[mood] + extra_genres))
        result = safe_fetch(
            genres=wanted,
            company=company,
            min_rating=min_rating,
            year_from=int(year_from),
            max_runtime=RUNTIME_OPTIONS[runtime_label],
            count=count,
        )
        if result is not None:
            movies, raw = result
            effective = [10751, 16] if company == FAMILY else wanted
            st.session_state.res_filters = {
                "movies": movies, "raw": raw,
                "wanted": effective, "min_rating": min_rating, "company": company,
            }

    if surprise_clicked:
        result = safe_fetch(
            genres=[],
            company=company,
            min_rating=7.0,
            year_from=1990,
            count=count,
            page=random.randint(1, 5),
        )
        if result is not None:
            movies, raw = result
            st.session_state.res_filters = {
                "movies": movies, "raw": raw,
                "wanted": [], "min_rating": 7.0, "company": company,
            }

    data = st.session_state.res_filters
    if data is not None:
        if not data["movies"]:
            st.warning("Ничего не найдено. Попробуй снизить рейтинг или изменить фильтры.")
        else:
            reasons = {
                m["id"]: explain_match(m, data["wanted"], data["min_rating"], data["company"])
                for m in data["movies"]
            }
            render_cards(data["movies"], "f", reasons)
            with st.expander("🔍 Посмотреть сырой ответ API"):
                st.json(data["raw"]["results"][:3])

# ------------------------------ Вкладка 2: Challenge ------------------------------
with tab_smart:
    st.write(
        "Напиши обычной фразой, например: "
        "«Нас четверо, хочется вечером чего-нибудь смешного, но не детского, желательно после 2018 года»."
    )
    st.caption(
        "AI только превращает текст в фильтры и объясняет выбор. "
        "Названия, рейтинги и годы берутся из TMDB, а не придумываются моделью."
    )

    if not get_llm_key():
        st.warning("Не найден ключ Groq — введи его в боковой панели слева или в файле .env.")

    user_text = st.text_area("Твой запрос", height=100)

    if st.button("🧠 Найти по описанию", type="primary", disabled=not get_llm_key()):
        if not user_text.strip():
            st.warning("Сначала напиши, что хочется посмотреть.")
        else:
            try:
                with st.spinner("AI разбирает запрос…"):
                    filters = parse_query_with_llm(user_text.strip())
            except requests.exceptions.HTTPError as error:
                filters = None
                code = error.response.status_code
                hints = {
                    400: "неверный запрос или название модели",
                    401: "ключ Groq не принят",
                    403: "нет доступа: проверь ключ и баланс/кредиты в консоли Groq",
                    404: "модель не найдена — измени поле «Модель Groq» слева",
                    429: "превышен лимит запросов или закончились кредиты",
                }
                st.error(f"LLM вернул ошибку {code}: {hints.get(code, 'см. ответ сервиса ниже')}")
                st.code(error.response.text[:400])
            except requests.exceptions.RequestException as error:
                filters = None
                st.error(f"Нет соединения с LLM ({type(error).__name__}). Проверь интернет или VPN.")
            except (ValueError, json.JSONDecodeError):
                filters = None
                st.error("AI вернул неожиданный ответ. Попробуй переформулировать запрос.")

            if filters is not None:
                company_for_api = FAMILY if filters["family"] else "—"
                fetch_args = dict(
                    genres=filters["genres"],
                    company=company_for_api,
                    min_rating=filters["min_rating"],
                    year_from=filters["year_from"],
                    year_to=filters["year_to"],
                    min_runtime=filters["min_runtime"],
                    max_runtime=filters["max_runtime"],
                    exclude_genres=filters["exclude_genres"],
                    count=6,
                )
                result = safe_fetch(**fetch_args)
                relaxed = False

                # Если ничего не нашлось — один раз смягчаем рейтинг и длительность.
                if result is not None and not result[0]:
                    relaxed = True
                    fetch_args["min_rating"] = max(0, filters["min_rating"] - 1.0)
                    fetch_args["min_runtime"] = None
                    fetch_args["max_runtime"] = None
                    result = safe_fetch(**fetch_args)

                if result is not None:
                    movies, raw = result
                    reasons = {}
                    if movies:
                        try:
                            with st.spinner("AI объясняет выбор…"):
                                reasons = explain_with_llm(user_text.strip(), movies)
                        except Exception:
                            st.info("Объяснения от AI получить не удалось — показываю фильмы без них.")
                    st.session_state.res_smart = {
                        "filters": filters, "movies": movies, "raw": raw,
                        "reasons": reasons, "relaxed": relaxed,
                    }

    smart = st.session_state.res_smart
    if smart is not None:
        f = smart["filters"]

        st.subheader("Как AI понял запрос")
        genre_names = [GENRES[g] for g in f["genres"]] or ["любые"]
        exclude_names = [GENRES[g] for g in f["exclude_genres"]] or ["—"]
        st.markdown(
            f"- **Жанры:** {', '.join(genre_names)}\n"
            f"- **Исключить:** {', '.join(exclude_names)}\n"
            f"- **Мин. рейтинг:** {f['min_rating']}\n"
            f"- **Год:** от {f['year_from']}" + (f" до {f['year_to']}" if f["year_to"] else "") + "\n"
            f"- **Длительность:** "
            f"{(str(f['min_runtime']) + '–') if f['min_runtime'] else ''}"
            f"{(str(f['max_runtime']) + ' мин') if f['max_runtime'] else 'любая'}\n"
            f"- **Семейный просмотр:** {'да' if f['family'] else 'нет'}\n"
            f"- **Сколько человек:** {f['group_size'] or '—'}"
        )
        if f["comment"]:
            st.caption(f"Комментарий AI: {f['comment']}")
        with st.expander("🧾 Проверенные фильтры (JSON)"):
            st.json(f)

        if smart["relaxed"]:
            st.info("По строгим фильтрам ничего не нашлось — я немного смягчил рейтинг и длительность.")

        if not smart["movies"]:
            st.warning("Ничего не найдено. Попробуй описать запрос иначе.")
        else:
            render_cards(smart["movies"], "s", smart["reasons"])
            with st.expander("🔍 Посмотреть сырой ответ API"):
                st.json(smart["raw"]["results"][:3])

# ------------------------------ Вкладка 3: Избранное ------------------------------
with tab_favs:
    favorites = list(st.session_state.favorites.values())
    if not favorites:
        st.write("Пока пусто. Добавляй фильмы кнопкой «⭐ В избранное».")
    else:
        render_cards(favorites, "fav")

st.divider()
st.caption(
    "This product uses the TMDB API but is not endorsed or certified by TMDB."
)
