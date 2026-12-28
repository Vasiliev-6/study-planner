import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import tkinter.font as tkfont

# NLP: классификация учебной задачи и извлечение параметров из текста.
# Используются только модули стандартной библиотеки Python.
import math
import json
import csv
import os
import tempfile
from pathlib import Path
import re
from collections import Counter
from datetime import date, datetime, timedelta

# Небольшая размеченная обучающая выборка, составленная для этого проекта.
TRAINING_EXAMPLES = {
    "Подготовка к экзамену": [
        "подготовиться к экзамену", "выучить экзаменационные билеты",
        "подготовка к зачету", "сдать контрольную", "повторить вопросы экзамена",
        "пройти тренировочный тест", "подготовиться к коллоквиуму",
        "решить пробный вариант экзамена", "подготовка к пересдаче",
        "выучить ответы на билеты", "подготовиться к контрольной работе",
        "подготовить ответы для зачета",
    ],
    "Практическая работа": [
        "решить задачи по математике", "написать программу на python",
        "выполнить лабораторную работу", "решить уравнения",
        "сделать практическое задание", "исправить ошибки в коде",
        "построить график функций", "выполнить упражнения",
        "создать базу данных sql", "разработать приложение",
        "выполнить практикум", "решить примеры по алгебре",
    ],
    "Письменная работа": [
        "написать реферат", "подготовить доклад", "сделать презентацию",
        "написать эссе", "оформить отчет", "написать курсовую работу",
        "составить конспект", "подготовить слайды к выступлению",
        "написать сочинение", "оформить исследовательскую работу",
        "подготовить текст доклада", "дописать дипломную работу",
    ],
    "Изучение теории": [
        "прочитать учебник", "изучить новую тему", "посмотреть лекцию",
        "прочитать статью", "изучить теоретический материал", "прослушать лекции",
        "прочитать главу книги", "разобрать теорию вероятности",
        "ознакомиться с материалом", "повторить теоретические определения",
        "изучить учебные материалы", "прочитать параграф учебника",
    ],
}

STOP_WORDS = {"и", "в", "на", "по", "к", "с", "до", "для", "за", "из", "о", "об", "это", "нужно", "надо", "мне", "сделать", "подготовить", "выполнить", "работа", "работу"}


def tokenize(text):
    """Токенизация, нижний регистр, стоп-слова и простая нормализация."""
    words = re.findall(r"[а-яa-z]+", text.lower().replace("ё", "е"))
    return [word[:5] for word in words if word not in STOP_WORDS and len(word) > 1]


class NaiveBayesClassifier:
    """Мультиномиальный наивный Байес со сглаживанием Лапласа."""

    def __init__(self, examples):
        self.document_counts = {}
        self.word_counts = {}
        self.vocabulary = set()
        for category, texts in examples.items():
            self.document_counts[category] = len(texts)
            counts = Counter(word for phrase in texts for word in tokenize(phrase))
            self.word_counts[category] = counts
            self.vocabulary.update(counts)
        self.total_documents = sum(self.document_counts.values())

    def predict(self, text):
        words = [word for word in tokenize(text) if word in self.vocabulary]
        if not words:
            return "Другое"
        scores = {}
        for category, counts in self.word_counts.items():
            score = math.log(self.document_counts[category] / self.total_documents)
            denominator = sum(counts.values()) + len(self.vocabulary)
            for word in words:
                score += math.log((counts[word] + 1) / denominator)
            scores[category] = score
        ordered = sorted(scores, key=scores.get, reverse=True)
        # При равных оценках модель не выбирает категорию произвольно.
        if len(ordered) > 1 and scores[ordered[0]] - scores[ordered[1]] < 0.1:
            return "Другое"
        return ordered[0]


classifier = NaiveBayesClassifier(TRAINING_EXAMPLES)

# Правила извлечения сущностей: числа, даты, единицы времени.
NUMBER_WORDS = {'ноль': 0, 'один': 1, 'одна': 1, 'одно': 1, 'два': 2, 'две': 2,
    'три': 3, 'четыре': 4, 'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9,
    'десять': 10, 'одиннадцать': 11, 'двенадцать': 12, 'пятнадцать': 15,
    'двадцать': 20, 'тридцать': 30, 'сорок': 40, 'пятьдесят': 50, 'шестьдесят': 60,
    'полтора': 1.5, 'полторы': 1.5}
NUM = r'[+-]?\d+(?:[.,]\d+)?|' + '|'.join(sorted(NUMBER_WORDS, key=len, reverse=True))
DURATION_PATTERN = re.compile(r'(?<![\w.,])(?P<number>' + NUM + r')\s*(?P<unit>час(?:а|ов)?|ч\.?|минут(?:а|ы)?|мин\.?)(?!\w)', re.I)
HALF_HOUR = re.compile(r'\bполчаса\b', re.I)
DATE_PATTERN = re.compile(r'(?<![\d.\-/])(\d{1,2})[./-](\d{1,2})(?:[./-](\d{4}|\d{2}))?(?![\d./-])')
ISO_DATE = re.compile(r'(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)')
MONTHS = {m: i for i, m in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split(),1)}
MONTH_DATE = re.compile(r'(?<!\d)(\d{1,2})\s+(' + '|'.join(MONTHS) + r')(?:\s+(\d{4})(?:\s*года?)?)?(?!\w)',re.I)
RELATIVE_DATE = re.compile(r'\b(?:послезавтра|завтра|сегодня|через\s+(' + NUM + r')\s+(?:день|дня|дней))\b',re.I)
WEEKDAY_FORMS = {'понедельник':0,'понедельника':0,'вторник':1,'вторника':1,'среду':2,'среды':2,
                 'четверг':3,'четверга':3,'пятницу':4,'пятницы':4,'субботу':5,'субботы':5,'воскресенье':6,'воскресенья':6,'понедельнику':0,'вторнику':1,'среде':2,'четвергу':3,'пятнице':4,'субботе':5,'воскресенью':6}
WEEKDAY_DATE = re.compile(r'\b(?:до|к|в)\s+(' + '|'.join(WEEKDAY_FORMS) + r')\b',re.I)


def number_value(raw):
    raw=raw.lower()
    return NUMBER_WORDS[raw] if raw in NUMBER_WORDS else float(raw.replace(',','.'))


def date_for_parts(day, month, year, today):
    try:
        day,month=int(day),int(month)
        if year:
            year=int(year)+(2000 if len(str(year))==2 else 0)
            result=date(year,month,day)
            if result<today: raise ValueError('Дедлайн уже прошёл. Укажите будущую дату.')
            return result
        for year in range(today.year,min(today.year+8,10000)):
            try: result=date(year,month,day)
            except ValueError: continue
            if result>=today: return result
    except (ValueError,TypeError) as exc:
        if str(exc).startswith('Дедлайн'): raise
    raise ValueError('Некорректная дата дедлайна. Проверьте день, месяц и год.')


def analyze_text(text, today=None):
    """Локальное NLP: извлечение параметров и классификация текста."""
    today=today or date.today(); text=text.strip()
    durations=list(DURATION_PATTERN.finditer(text)); halves=list(HALF_HOUR.finditer(text))
    spans=[m.span() for m in durations+halves]
    def free(match): return all(not (match.start()<b and a<match.end()) for a,b in spans)
    found=[]
    for pat,kind in [(ISO_DATE,'iso'),(DATE_PATTERN,'numeric'),(MONTH_DATE,'month'),(RELATIVE_DATE,'relative'),(WEEKDAY_DATE,'weekday')]:
        found.extend((m,kind) for m in pat.finditer(text) if free(m))
    # ISO-формат и числовые шаблоны могут пересекаться; оставляем более длинный шаблон.
    unique=[]
    for m,kind in sorted(found,key=lambda v:(v[0].start(),-len(v[0].group()))):
        if not any(m.start()<other.end() and other.start()<m.end() for other,_ in unique): unique.append((m,kind))
    if len(unique)>1: raise ValueError('Укажите только один дедлайн в тексте.')
    deadline=None
    if unique:
        m,kind=unique[0]; spans.append(m.span())
        if kind=='iso':
            y,mo,d=m.groups(); deadline=date_for_parts(d,mo,y,today)
        elif kind=='numeric':
            d,mo,y=m.groups(); deadline=date_for_parts(d,mo,y,today)
        elif kind=='month':
            d,mo,y=m.groups(); deadline=date_for_parts(d,MONTHS[mo.lower()],y,today)
        elif kind=='weekday':
            delta=(WEEKDAY_FORMS[m.group(1).lower()]-today.weekday())%7; deadline=today+timedelta(days=delta)
        else:
            try:
                offset=number_value(m.group(1)) if m.group(1) else {'сегодня':0,'завтра':1,'послезавтра':2}[m.group().lower()]
                if offset<0 or int(offset)!=offset: raise ValueError
                deadline=today+timedelta(days=offset)
            except (ValueError,OverflowError): raise ValueError('Укажите целое неотрицательное количество дней.') from None
    hours=None
    if durations or halves:
        numbers=[number_value(m.group('number')) for m in durations]
        hours=sum(n/(60 if m.group('unit').lower().startswith('мин') else 1) for n,m in zip(numbers,durations))+0.5*len(halves)
        if any(n<=0 for n in numbers) or not math.isfinite(hours) or not 0<hours<=10000:
            raise ValueError('Длительность должна быть больше нуля и не превышать 10 000 часов.')
    prefix=re.compile(r'\b(?:до|к|за|на|сроком|дедлайн|длительность|займет|займёт|срок)\s*[:=]?\s*$',re.I)
    removed=[]
    for a,b in sorted(spans):
        match=prefix.search(text[:a]); a=match.start() if match else a
        if removed and re.fullmatch(r'[\s,;+]*(?:и\s*)?',text[removed[-1][1]:a],re.I): removed[-1]=(removed[-1][0],b)
        else: removed.append((a,b))
    name=text
    for a,b in reversed(removed): name=name[:a]+' '+name[b:]
    name=re.sub(r'\s+',' ',name).strip(' ,;:—–-.')
    name=re.sub(r'\s+и$','',name,flags=re.I).strip()
    return {'name':name,'duration':hours,'deadline':deadline.strftime('%d.%m.%Y') if deadline else None,'category':classifier.predict(name)}


# --- Валидация, коррекция и планирование (не требуют графического окна) ---
DATE_FMT = '%d.%m.%Y'
WEEKDAYS = ['Понедельник', 'Вторник', 'Среда', 'Четверг', 'Пятница', 'Суббота', 'Воскресенье']
# Только однозначные опечатки: остальные слова остаются без изменений.
TYPO_MAP = {'чса':'часа', 'чсаов':'часов', 'часво':'часов', 'часав':'часов',
            'минутаа':'минута', 'минту':'минут', 'минтут':'минут', 'завтр':'завтра',
            'завтраа':'завтра', 'завтро':'завтра', 'севодня':'сегодня', 'сегондя':'сегодня',
            'послезавтр':'послезавтра', 'дедлйн':'дедлайн', 'рефраат':'реферат',
            'рефрат':'реферат', 'презинтация':'презентация', 'екзамен':'экзамен'}


def typo_distance(a, b):
    """Расстояние редактирования с учетом перестановки соседних букв."""
    dp=[[i+j for j in range(len(b)+1)] for i in range(len(a)+1)]
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(a[i-1]!=b[j-1]))
            if i>1 and j>1 and a[i-1]==b[j-2] and a[i-2]==b[j-1]: dp[i][j]=min(dp[i][j],dp[i-2][j-2]+1)
    return dp[-1][-1]


def correct_text(text):
    changes=[]
    lexicon={'сегодня','завтра','послезавтра','дедлайн','реферат','презентация','экзамен','экзамену','лабораторная','курсовая','контрольная'}
    known=lexicon|set(NUMBER_WORDS)|set(MONTHS)|set(WEEKDAY_FORMS)|{'час','часа','часов','минут','минуты','минута'}
    known.update(w for phrases in TRAINING_EXAMPLES.values() for phrase in phrases for w in re.findall(r'[а-яё]+',phrase.lower()))
    # Вне словаря исправляем лишь однозначные близкие варианты в небольшом лексиконе.
    def replace(m):
        word=m.group(); w=word.lower(); fixed=TYPO_MAP.get(w)
        if fixed is None and w not in known and 5<=len(w)<=20:
            candidates=[v for v in lexicon if abs(len(w)-len(v))<=1 and typo_distance(w,v)==1 and (v in {'завтра','сегодня','послезавтра','дедлайн'} or sorted(w)==sorted(v))]
            if len(candidates)==1: fixed=candidates[0]
        if fixed is None: return word
        if word[0].isupper(): fixed=fixed.capitalize()
        changes.append(f'{word} → {fixed}'); return fixed
    return re.sub(r'[а-яёА-ЯЁ]+',replace,text),changes


def parse_date(raw, today=None):
    today = today or date.today()
    raw = raw.strip().replace('/', '.').replace('-', '.')
    try:
        parsed = datetime.strptime(raw, DATE_FMT).date()
    except ValueError:
        raise ValueError('Некорректная дата. Введите существующую дату в формате ДД.ММ.ГГГГ, например ' + (today + timedelta(days=1)).strftime(DATE_FMT)) from None
    if parsed < today:
        raise ValueError('Дата уже прошла. Выберите сегодня или будущую дату.')
    return parsed


def parse_minutes(raw):
    try:
        hours = float(raw.strip().replace(',', '.'))
        if not math.isfinite(hours) or not 0 < hours <= 10000:
            raise ValueError
        return max(1, math.ceil(hours * 60 - 1e-9))
    except (ValueError, OverflowError):
        raise ValueError('Длительность должна быть положительным числом (до 10 000 часов), например 1,5 или 2.') from None


def parse_clock(raw):
    raw = raw.strip().replace('.', ':')
    if not re.fullmatch(r'\d{1,2}:\d{1,2}', raw):
        raise ValueError('Введите время в формате ЧЧ:ММ, например 09:00.')
    try:
        return datetime.strptime(raw, '%H:%M').time()
    except ValueError:
        raise ValueError('Некорректное время. Часы: 00–23, минуты: 00–59.') from None


def make_slot(day, start, end, today=None):
    d = parse_date(day, today)
    a, b = datetime.combine(d, parse_clock(start)), datetime.combine(d, parse_clock(end))
    if b <= a:
        raise ValueError('Конец окна должен быть позже начала. Ночное окно разделите на два дня.')
    return (a, b)


def overlaps(slots):
    ordered = sorted(slots)
    return any(b[0] < a[1] for a, b in zip(ordered, ordered[1:]))


def usable_slots(slots, now):
    # Просроченная часть сегодняшнего окна недоступна.
    cutoff = now.replace(second=0, microsecond=0)
    if now > cutoff: cutoff += timedelta(minutes=1)
    return [(max(a, cutoff), b) for a,b in sorted(slots) if b > max(a, cutoff)]


def capacity_to(slots, deadline):
    limit = datetime.combine(deadline, datetime.max.time())
    return sum(max(0, int((min(b, limit)-a).total_seconds() // 60)) for a,b in slots if a < limit)


def select_greedy(tasks, slots):
    selected, used = [], 0
    for i in sorted(range(len(tasks)), key=lambda i: (tasks[i]['deadline'], i)):
        t = tasks[i]
        if used + t['minutes'] <= capacity_to(slots, t['deadline']):
            selected.append(i); used += t['minutes']
    return selected


def select_optimal(tasks, slots):
    # Точный перебор вариантов с динамическим программированием.
    # Для каждого числа завершённых задач оставляем вариант с минимальной суммой минут.
    # При EDF это доминирует более длинные варианты: дедлайны уже отсортированы.
    states = {0: (0, ())}
    for i in sorted(range(len(tasks)), key=lambda i: (tasks[i]['deadline'], i)):
        t = tasks[i]; cap = capacity_to(slots, t['deadline'])
        for k, (used, ids) in list(states.items()):
            new = used + t['minutes']
            if new <= cap and (k+1 not in states or new < states[k+1][0]):
                states[k+1] = (new, ids + (i,))
    return list(states[max(states)][1])


def schedule(tasks, slots, algorithm, now=None):
    now = now or datetime.now()
    if overlaps(slots): raise ValueError('Свободные окна пересекаются. Исправьте их перед планированием.')
    windows = usable_slots(slots, now)
    ids = (select_optimal if algorithm == 'optimal' else select_greedy)(tasks, windows)
    result = []; cursor = 0
    remaining = list(windows)
    for i in ids:
        left = tasks[i]['minutes']
        while left > 0:
            a,b = remaining[cursor]
            use = min(left, int((b-a).total_seconds()//60))
            end = a + timedelta(minutes=use)
            result.append((i,a,end)); left -= use
            remaining[cursor] = (end,b)
            if end == b: cursor += 1
    missed = [i for i in range(len(tasks)) if i not in ids]
    return result, ids, missed


def verify_plan(tasks, slots, plan, selected, now=None):
    actual = Counter()
    problems = []
    available = usable_slots(slots, now or datetime.now())
    if overlaps([(a,b) for i,a,b in plan]): problems.append('Пересечение запланированных задач.')
    for i,a,b in plan:
        if b <= a or b.date() > tasks[i]['deadline']: problems.append('Ошибка срока или интервала.')
        if not any(x <= a < b <= y for x,y in available): problems.append('Задача вышла за свободное окно.')
        actual[i] += int((b-a).total_seconds()//60)
    if set(actual) != set(selected) or any(actual[i] != tasks[i]['minutes'] for i in selected):
        problems.append('Проверка длительности не пройдена.')
    return problems


def demo_data(scenario, today=None):
    today = today or date.today(); d = today + timedelta(days=1); d2 = d + timedelta(days=1)
    def t(name, minutes, deadline): return {'name':name,'minutes':minutes,'deadline':deadline,'category':classifier.predict(name)}
    def s(day, a,b): return make_slot(day.strftime(DATE_FMT),a,b,today)
    if scenario == 1:
        return [t('Написать реферат',120,d),t('Решить задачи по математике',60,d2)], [s(d,'16:00','18:00'),s(d2,'15:00','17:00')]
    if scenario == 2:
        return [t('Подготовка к экзамену',120,d),t('Сделать презентацию',60,d),t('Решить задачи',60,d),t('Прочитать учебник',60,d2)], [s(d,'15:00','17:00'),s(d2,'16:00','17:00')]
    return [t('Написать курсовую работу',180,d),t('Сделать презентацию',60,d),t('Изучить теорию',60,d)], [s(d,'15:00','17:00')]


def format_hours(minutes):
    h,m = divmod(minutes,60)
    return ' '.join(v for v in (f'{h} ч' if h else '',f'{m} мин' if m else '') if v) or '0 мин'


# --- Сохранение проекта и экспорт ---
def project_payload(tasks, slots):
    return {'version':1,'tasks':[{'name':t['name'],'minutes':t['minutes'],'deadline':t['deadline'].isoformat()} for t in tasks],
            'windows':[{'start':a.isoformat(timespec='minutes'),'end':b.isoformat(timespec='minutes')} for a,b in slots]}


def load_project(path):
    with open(path,encoding='utf-8-sig') as file: data=json.load(file)
    if not isinstance(data,dict) or data.get('version')!=1: raise ValueError('Неподдерживаемый формат проекта.')
    try:
        tasks=[]; slots=[]; task_rows=data['tasks']; window_rows=data['windows']
        if not isinstance(task_rows,list) or not isinstance(window_rows,list): raise ValueError
        if len(task_rows)>1000 or len(window_rows)>2000: raise ValueError('Слишком много записей в файле.')
        for row in task_rows:
            name=row['name']; minutes=row['minutes']; deadline=date.fromisoformat(row['deadline'])
            if not isinstance(name,str) or not name.strip() or len(name)>300 or type(minutes)!=int or not 1<=minutes<=600000: raise ValueError
            tasks.append({'name':name,'minutes':minutes,'deadline':deadline,'category':classifier.predict(name)})
        for row in window_rows:
            a,b=datetime.fromisoformat(row['start']),datetime.fromisoformat(row['end'])
            if a.tzinfo or b.tzinfo or a.date()!=b.date() or b<=a or a.second or b.second or a.microsecond or b.microsecond: raise ValueError
            slots.append((a,b))
        if overlaps(slots): raise ValueError('В сохраненном проекте есть пересекающиеся окна.')
    except (KeyError,TypeError,AttributeError,ValueError) as e:
        raise ValueError('Не удалось прочитать данные проекта: '+(str(e) or 'некорректная запись')) from None
    return tasks,slots


def save_project(path,tasks,slots):
    path=Path(path); tmp=None
    try:
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,delete=False) as f:
            tmp=f.name; json.dump(project_payload(tasks,slots),f,ensure_ascii=False,indent=2); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path); tmp=None
    finally:
        if tmp: os.unlink(tmp)


def safe_csv_cell(value):
    s=str(value)
    return "'"+s if s.lstrip().startswith(('=','+','-','@')) else s


def export_csv(path,tasks,plan,missed):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';'); writer.writerow(['Статус','Задача','Категория','Дата','Начало','Конец','Минуты','Дедлайн'])
        for i,a,b in plan:
            t=tasks[i]; writer.writerow(['Запланировано',safe_csv_cell(t['name']),t['category'],a.strftime(DATE_FMT),a.strftime('%H:%M'),b.strftime('%H:%M'),int((b-a).total_seconds()//60),t['deadline'].strftime(DATE_FMT)])
        for i in missed:
            t=tasks[i]; writer.writerow(['Не вмещается',safe_csv_cell(t['name']),t['category'],'','','',t['minutes'],t['deadline'].strftime(DATE_FMT)])


# --- Настольное приложение ---
BG='#F2F5F9'; CARD='#FFFFFF'; INK='#142D46'; MUTED='#53677B'; LINE='#D9E1E9'; BLUE='#176B87'; BLUE_DARK='#10536A'; SELECT='#D7ECF5'; RED='#AF3034'; GREEN='#16724B'

class PlannerApp:
    def __init__(self,root):
        self.root=root; self.tasks=[]; self.slots=[]; self.last_plan=None; self.path=None; self.dirty=False
        self.task_edit=None; self.slot_edit=None
        root.title('Интеллектуальный планировщик учебного расписания')
        root.geometry(f'{min(1080,max(820,root.winfo_screenwidth()-70))}x{min(740,max(590,root.winfo_screenheight()-100))}')
        root.minsize(820,590); root.configure(bg=BG); root.protocol('WM_DELETE_WINDOW',self.on_close)
        # Системный шрифт и явная палитра: интерфейс остается читаемым в светлой и темной теме macOS.
        self.font=tuple(tkfont.nametofont('TkDefaultFont').actual()[k] for k in ('family','size'))
        self.family=self.font[0]; self.style=ttk.Style(root)
        if 'clam' in self.style.theme_names(): self.style.theme_use('clam')
        self.style.configure('TButton',font=(self.family,11),padding=(11,7),background=CARD,foreground=INK,bordercolor=LINE,relief='flat')
        self.style.map('TButton',background=[('active',SELECT),('disabled',BG)],foreground=[('disabled',MUTED)])
        self.style.configure('Accent.TButton',font=(self.family,11,'bold'),padding=(12,8),background=BLUE,foreground='white',bordercolor=BLUE,relief='flat')
        self.style.map('Accent.TButton',background=[('active',BLUE_DARK),('disabled',LINE)],foreground=[('disabled',MUTED)])
        self.style.configure('TMenubutton',font=(self.family,11),padding=(11,7),background=CARD,foreground=INK,bordercolor=LINE,relief='flat')
        self.style.map('TMenubutton',background=[('active',SELECT)])
        self.style.configure('TNotebook',background=BG,borderwidth=0,tabmargins=(0,0,0,0))
        self.style.configure('TNotebook.Tab',font=(self.family,12,'bold'),padding=(16,10),background=BG,foreground=MUTED,bordercolor=LINE)
        self.style.map('TNotebook.Tab',background=[('selected',CARD),('active',SELECT)],foreground=[('selected',BLUE)])
        self.style.configure('Treeview',background=CARD,fieldbackground=CARD,foreground=INK,bordercolor=LINE,rowheight=32,font=(self.family,11),borderwidth=1,relief='flat')
        self.style.map('Treeview',background=[('selected',SELECT)],foreground=[('selected',INK)])
        self.style.configure('Treeview.Heading',background='#E8EFF5',foreground=INK,font=(self.family,10,'bold'),padding=(8,8),relief='flat')
        self.style.configure('Vertical.TScrollbar',background='#D4DEE7',troughcolor=BG,bordercolor=LINE,arrowcolor=MUTED)
        outer=tk.Frame(root,bg=BG); outer.pack(fill='both',expand=True,padx=18,pady=14)
        header=tk.Frame(outer,bg=BG); header.pack(fill='x',pady=(0,12))
        self.label(header,'Учебный планировщик',size=17,bold=True,bg=BG).pack(side='left')
        self.button(header,'Очистить',self.clear).pack(side='right',padx=(5,0))
        self.demo_btn=ttk.Menubutton(header,text='Демо',width=7); self.demo_btn.pack(side='right',padx=5)
        menu=tk.Menu(self.demo_btn,tearoff=False); self.demo_btn.configure(menu=menu)
        for n,text in [(1,'Времени хватает'),(2,'Близкие дедлайны'),(3,'Времени мало')]: menu.add_command(label=text,command=lambda n=n:self.load_demo(n))
        self.button(header,'Сохранить',self.save).pack(side='right',padx=5)
        self.button(header,'Открыть',self.open).pack(side='right',padx=5)
        self.nb=ttk.Notebook(outer)
        self.task_tab=tk.Frame(self.nb,bg=CARD); self.slot_tab=tk.Frame(self.nb,bg=CARD); self.plan_tab=tk.Frame(self.nb,bg=CARD)
        self.nb.add(self.task_tab,text='Задачи'); self.nb.add(self.slot_tab,text='Свободные окна'); self.nb.add(self.plan_tab,text='Расписание')
        status_frame=tk.Frame(outer,bg=BG); status_frame.pack(side='bottom',fill='x',pady=(8,0))
        self.status=tk.StringVar(value=''); self.label(status_frame,textvariable=self.status,color=MUTED,bg=BG,size=10).pack(side='left',fill='x',expand=True)
        self.count=tk.StringVar(); self.label(status_frame,textvariable=self.count,bg=BG,color=MUTED,size=10).pack(side='right')
        self.nb.pack(fill='both',expand=True)
        self.build_tasks(); self.build_slots(); self.build_plan(); self.refresh(); self.nlp.focus_set()
        modifier='Command' if root.tk.call('tk','windowingsystem')=='aqua' else 'Control'
        root.bind(f'<{modifier}-s>',lambda e:(self.save(),'break')[1]); root.bind(f'<{modifier}-o>',lambda e:(self.open(),'break')[1])

    def label(self,parent,text='',size=11,bold=False,bg=CARD,color=INK,**kw):
        return tk.Label(parent,text=text,font=(self.family,size,'bold' if bold else 'normal'),fg=color,bg=bg,anchor='w',**kw)

    def button(self,parent,text,command,accent=False): return ttk.Button(parent,text=text,command=command,style='Accent.TButton' if accent else 'TButton')

    def field(self,parent,width=18):
        # tk.Entry с явным цветом и шириной курсора вместо ttk.Entry.
        e=tk.Entry(parent,width=width,font=(self.family,12),background='#FFFFFF',foreground=INK,insertbackground='#10253D',
                   insertwidth=2,insertontime=600,insertofftime=0,selectbackground=SELECT,selectforeground=INK,
                   highlightthickness=1,highlightbackground=LINE,highlightcolor=BLUE,relief='flat',bd=7,takefocus=True)
        e.bind('<KeyPress>',lambda event:self.clear_error(e),add='+')
        return e

    def set_entry(self,e,value=''):
        e.delete(0,'end'); e.insert(0,value); self.clear_error(e)

    def clear_error(self,e): e.configure(highlightcolor=BLUE,highlightbackground=LINE)

    def fail(self,msg,field=None):
        self.status.set('Ошибка: '+msg)
        if field: field.configure(highlightcolor=RED,highlightbackground=RED)
        messagebox.showwarning('Проверьте ввод',msg,parent=self.root)
        if field: field.focus_set()

    def tree(self,parent,columns,widths,stretch=0,height=7):
        wrap=tk.Frame(parent,bg=CARD); wrap.pack(fill='both',expand=True,pady=(8,0))
        tree=ttk.Treeview(wrap,columns=[str(i) for i in range(len(columns))],show='headings',selectmode='browse',height=height)
        for i,(name,w) in enumerate(zip(columns,widths)):
            tree.heading(str(i),text=name); tree.column(str(i),width=w,minwidth=60,stretch=i==stretch,anchor='w' if i==0 else 'center')
        tree.tag_configure('even',background='#F3F7FA'); tree.tag_configure('odd',background=CARD)
        sc=ttk.Scrollbar(wrap,orient='vertical',command=tree.yview); tree.configure(yscrollcommand=sc.set)
        tree.pack(side='left',fill='both',expand=True); sc.pack(side='right',fill='y')
        return tree

    def build_tasks(self):
        p=tk.Frame(self.task_tab,bg=CARD); p.pack(fill='both',expand=True,padx=18,pady=14)
        self.label(p,'Задача обычным текстом',bold=True,size=12).pack(anchor='w',pady=(0,6))
        row=tk.Frame(p,bg=CARD); row.pack(fill='x'); self.nlp=self.field(row,45); self.nlp.pack(side='left',fill='x',expand=True,padx=(0,8))
        self.button(row,'Распознать и исправить',self.recognize,True).pack(side='right'); self.nlp.bind('<Return>',lambda e:(self.recognize(),'break')[1])
        self.nlp_msg=tk.Label(p,text='',fg=BLUE_DARK,bg=CARD,font=(self.family,10),anchor='w',wraplength=700,justify='left')
        # Результат распознавания занимает место только после действия пользователя.
        self.nlp_msg.pack(anchor='w',fill='x',pady=(5,0)); self.nlp_msg.pack_forget()
        tk.Frame(p,bg=LINE,height=1).pack(fill='x',pady=12)
        form=tk.Frame(p,bg=CARD); form.pack(fill='x'); form.columnconfigure(0,weight=4); form.columnconfigure(1,weight=1); form.columnconfigure(2,weight=2)
        for col,text in [(0,'Название задачи'),(1,'Часы'),(2,'Дедлайн (дд.мм.гггг)')]: self.label(form,text,color=MUTED,size=10).grid(row=0,column=col,sticky='w',padx=(0,10),pady=(0,4))
        self.name=self.field(form,28); self.hours=self.field(form,8); self.deadline=self.field(form,16)
        for col,e in enumerate([self.name,self.hours,self.deadline]): e.grid(row=1,column=col,sticky='ew',padx=(0,10)); e.bind('<Return>',lambda ev:(self.add_task(),'break')[1])
        self.task_submit=self.button(form,'Добавить',self.add_task,True); self.task_submit.grid(row=1,column=3,sticky='ew')
        self.task_cancel=self.button(form,'Отмена',self.reset_task); self.task_cancel.grid(row=1,column=4,padx=(6,0)); self.task_cancel.grid_remove()
        bar=tk.Frame(p,bg=CARD); bar.pack(side='bottom',fill='x',pady=(10,0))
        self.button(bar,'Изменить',self.edit_task).pack(side='left'); self.button(bar,'Удалить',self.delete_task).pack(side='left',padx=6)
        self.button(bar,'Свободные окна →',lambda:self.nb.select(self.slot_tab),True).pack(side='right')
        self.task_tree=self.tree(p,['Задача','Длительность','Дедлайн','Категория (ИИ)'],[290,120,125,190]); self.task_tree.bind('<Double-1>',lambda e:self.edit_task())

    def nlp_feedback(self,msg):
        self.nlp_msg.config(text=msg)
        if msg:
            self.nlp_msg.pack(anchor='w',fill='x',pady=(6,0),after=self.nlp.master)
        else: self.nlp_msg.pack_forget()

    def recognize(self):
        raw=self.nlp.get().strip()
        if not raw: self.fail('Введите описание учебной задачи.',self.nlp); return
        if len(raw)>1000: self.fail('Описание должно быть не длиннее 1000 символов.',self.nlp); return
        fixed,changes=correct_text(raw)
        try: d=analyze_text(fixed)
        except ValueError as ex: self.fail(str(ex),self.nlp); return
        self.set_entry(self.nlp,fixed); self.set_entry(self.name,d['name']); self.set_entry(self.hours,'' if d['duration'] is None else format(d['duration'],'.15g')); self.set_entry(self.deadline,d['deadline'] or '')
        missing=[(label,field) for label,field,value in [('название',self.name,d['name']),('длительность',self.hours,d['duration']),('дедлайн',self.deadline,d['deadline'])] if not value]
        msg=('Исправлено: '+', '.join(changes)+'. ' if changes else '')+'Категория: '+d['category']+'.'
        if missing: msg+=' Не хватает: '+', '.join(m[0] for m in missing)+'.'
        self.nlp_feedback(msg); self.status.set('Распознано' if not missing else 'Нужно уточнить данные')
        if missing: self.fail('Уточните: '+', '.join(m[0] for m in missing)+'.',missing[0][1])
        else: self.name.focus_set()

    def reset_task(self):
        self.task_edit=None; self.task_submit.config(text='Добавить'); self.task_cancel.grid_remove()
        for e in [self.name,self.hours,self.deadline,self.nlp]: self.set_entry(e)
        self.nlp_feedback(''); self.nlp.focus_set()

    def add_task(self):
        if self.task_edit is None and len(self.tasks)>=1000: self.fail('В одном проекте может быть не более 1000 задач.'); return
        name=self.name.get().strip()
        if not name or not re.search(r'[a-zа-яё]',name,re.I) or len(name)>300: self.fail('Введите название задачи (до 300 символов).',self.name); return
        try: mins=parse_minutes(self.hours.get())
        except ValueError as ex: self.fail(str(ex),self.hours); return
        try: deadline=parse_date(self.deadline.get())
        except ValueError as ex: self.fail(str(ex),self.deadline); return
        if any(i!=self.task_edit and t['name'].casefold()==name.casefold() and t['deadline']==deadline and t['minutes']==mins for i,t in enumerate(self.tasks)):
            self.fail('Такая задача уже есть.',self.name); return
        task={'name':name,'minutes':mins,'deadline':deadline,'category':classifier.predict(name)}
        edited=self.task_edit is not None
        if edited: self.tasks[self.task_edit]=task
        else: self.tasks.append(task)
        self.reset_task(); self.changed('Задача изменена.' if edited else 'Задача добавлена.')

    def selected_index(self,tree,msg):
        selection=tree.selection()
        if not selection: self.fail(msg); return None
        return int(selection[0])

    def edit_task(self):
        i=self.selected_index(self.task_tree,'Выберите задачу в таблице.')
        if i is None: return
        self.task_edit=i; t=self.tasks[i]
        self.set_entry(self.nlp); self.nlp_feedback(''); self.set_entry(self.name,t['name']); self.set_entry(self.hours,format(t['minutes']/60,'.15g')); self.set_entry(self.deadline,t['deadline'].strftime(DATE_FMT))
        self.task_submit.config(text='Сохранить'); self.task_cancel.grid(); self.name.focus_set()

    def delete_task(self):
        i=self.selected_index(self.task_tree,'Выберите задачу в таблице.')
        if i is None: return
        self.tasks.pop(i); self.reset_task(); self.changed('Задача удалена.')

    def build_slots(self):
        p=tk.Frame(self.slot_tab,bg=CARD); p.pack(fill='both',expand=True,padx=18,pady=14)
        form=tk.Frame(p,bg=CARD); form.pack(fill='x'); form.columnconfigure(0,weight=2); form.columnconfigure(1,weight=1); form.columnconfigure(2,weight=1)
        for col,text in [(0,'Дата (ДД.ММ.ГГГГ)'),(1,'Начало (ЧЧ:ММ)'),(2,'Конец (ЧЧ:ММ)')]: self.label(form,text,color=MUTED,size=10).grid(row=0,column=col,sticky='w',padx=(0,10),pady=(0,4))
        self.slot_day=self.field(form,15); self.start=self.field(form,10); self.end=self.field(form,10)
        self.set_entry(self.slot_day,(date.today()+timedelta(days=1)).strftime(DATE_FMT))
        for col,e in enumerate([self.slot_day,self.start,self.end]): e.grid(row=1,column=col,sticky='ew',padx=(0,10)); e.bind('<Return>',lambda ev:(self.add_slot(),'break')[1])
        self.slot_submit=self.button(form,'Добавить окно',self.add_slot,True); self.slot_submit.grid(row=1,column=3,sticky='ew')
        self.slot_cancel=self.button(form,'Отмена',self.reset_slot); self.slot_cancel.grid(row=1,column=4,padx=(6,0)); self.slot_cancel.grid_remove()
        bar=tk.Frame(p,bg=CARD); bar.pack(side='bottom',fill='x',pady=(10,0)); self.button(bar,'Изменить',self.edit_slot).pack(side='left'); self.button(bar,'Удалить',self.delete_slot).pack(side='left',padx=6)
        self.button(bar,'Расписание →',lambda:self.nb.select(self.plan_tab),True).pack(side='right')
        self.slot_tree=self.tree(p,['Дата','День недели','Начало','Конец','Длительность'],[135,160,100,100,130]); self.slot_tree.bind('<Double-1>',lambda e:self.edit_slot())

    def reset_slot(self,reset_date=False):
        self.slot_edit=None; self.slot_submit.config(text='Добавить окно'); self.slot_cancel.grid_remove()
        if reset_date: self.set_entry(self.slot_day,(date.today()+timedelta(days=1)).strftime(DATE_FMT))
        self.set_entry(self.start); self.set_entry(self.end)

    def add_slot(self):
        if self.slot_edit is None and len(self.slots)>=2000: self.fail('В одном проекте может быть не более 2000 окон.'); return
        try: d=parse_date(self.slot_day.get())
        except ValueError as ex: self.fail(str(ex),self.slot_day); return
        try: a=datetime.combine(d,parse_clock(self.start.get()))
        except ValueError as ex: self.fail(str(ex),self.start); return
        try: b=datetime.combine(d,parse_clock(self.end.get()))
        except ValueError as ex: self.fail(str(ex),self.end); return
        if b<=a: self.fail('Конец окна должен быть позже начала.',self.end); return
        if b<=datetime.now(): self.fail('Это окно уже закончилось.',self.slot_day); return
        for i,(x,y) in enumerate(self.slots):
            if i!=self.slot_edit and a<y and x<b:
                self.fail(f'Окно пересекается с {x:%d.%m.%Y} {x:%H:%M}–{y:%H:%M}.',self.start); return
        edited=self.slot_edit is not None
        if edited: self.slots[self.slot_edit]=(a,b)
        else: self.slots.append((a,b))
        self.set_entry(self.slot_day,d.strftime(DATE_FMT)); self.reset_slot(); self.changed('Окно изменено.' if edited else 'Свободное окно добавлено.'); self.start.focus_set()

    def edit_slot(self):
        i=self.selected_index(self.slot_tree,'Выберите свободное окно в таблице.')
        if i is None: return
        a,b=self.slots[i]; self.slot_edit=i; self.set_entry(self.slot_day,a.strftime(DATE_FMT)); self.set_entry(self.start,a.strftime('%H:%M')); self.set_entry(self.end,b.strftime('%H:%M'))
        self.slot_submit.config(text='Сохранить'); self.slot_cancel.grid(); self.start.focus_set()

    def delete_slot(self):
        i=self.selected_index(self.slot_tree,'Выберите свободное окно в таблице.')
        if i is None: return
        self.slots.pop(i); self.reset_slot(); self.changed('Свободное окно удалено.')

    def build_plan(self):
        p=tk.Frame(self.plan_tab,bg=CARD); p.pack(fill='both',expand=True,padx=18,pady=14)
        top=tk.Frame(p,bg=CARD); top.pack(fill='x')
        self.button(top,'Жадный',lambda:self.calculate('greedy')).pack(side='left')
        self.button(top,'Оптимальный',lambda:self.calculate('optimal')).pack(side='left',padx=6)
        self.button(top,'Сравнить алгоритмы',self.compare,True).pack(side='left')
        self.export_btn=self.button(top,'Экспорт CSV',self.export); self.export_btn.pack(side='right'); self.export_btn.state(['disabled'])
        self.check_btn=self.button(top,'Проверить',self.check); self.check_btn.pack(side='right',padx=6); self.check_btn.state(['disabled'])
        self.summary=self.label(p,'',bold=True,color=BLUE_DARK,size=12,wraplength=900,justify='left'); self.summary.pack(anchor='w',fill='x',pady=(12,0))
        self.verify_label=self.label(p,'',size=10,color=GREEN,wraplength=730); self.verify_label.pack(side='bottom',fill='x',anchor='w',pady=(9,0))
        bottom=tk.Frame(p,bg=CARD); bottom.pack(side='bottom',fill='x')
        self.missed_tree=ttk.Treeview(bottom,columns=('name','date','duration'),show='headings',selectmode='none',height=2)
        for col,text,w in [('name','Задача',420),('date','Дедлайн',125),('duration','Длительность',120)]:
            self.missed_tree.heading(col,text=text); self.missed_tree.column(col,width=w,stretch=col=='name',anchor='w' if col=='name' else 'center')
        scrollbar=ttk.Scrollbar(bottom,orient='vertical',command=self.missed_tree.yview); self.missed_tree.configure(yscrollcommand=scrollbar.set)
        self.missed_tree.pack(side='left',fill='x',expand=True); scrollbar.pack(side='right',fill='y')
        self.missed_label=self.label(p,'Не вмещается',bold=True,size=11); self.missed_label.pack(side='bottom',anchor='w',pady=(10,3))
        self.plan_tree=self.tree(p,['Задача','Дата','Начало','Конец','Длительность'],[320,120,90,90,120],height=5)

    def wipe_plan(self):
        self.last_plan=None; self.plan_tree.delete(*self.plan_tree.get_children()); self.missed_tree.delete(*self.missed_tree.get_children()); self.summary.configure(text=''); self.verify_label.configure(text=''); self.missed_label.configure(text='Не вмещается')
        self.export_btn.state(['disabled']); self.check_btn.state(['disabled'])

    def refresh(self):
        for tree in [self.task_tree,self.slot_tree]: tree.delete(*tree.get_children())
        for i,t in enumerate(self.tasks): self.task_tree.insert('','end',iid=str(i),values=(t['name'],format_hours(t['minutes']),t['deadline'].strftime(DATE_FMT),t['category']),tags=('even' if i%2 else 'odd',))
        for i,(a,b) in enumerate(self.slots): self.slot_tree.insert('','end',iid=str(i),values=(a.strftime(DATE_FMT),WEEKDAYS[a.weekday()],a.strftime('%H:%M'),b.strftime('%H:%M'),format_hours(int((b-a).total_seconds()//60))),tags=('even' if i%2 else 'odd',))
        self.wipe_plan(); self.count.set(f'Задач: {len(self.tasks)}  |  Окон: {len(self.slots)}'); self.update_title()

    def update_title(self):
        name=Path(self.path).stem if self.path else 'Интеллектуальный планировщик учебного расписания'
        self.root.title(('● ' if self.dirty else '')+name)

    def changed(self,msg):
        self.dirty=True; self.refresh(); self.status.set(msg)

    def ready(self):
        if not self.tasks or not self.slots: self.fail('Добавьте хотя бы одну задачу и одно свободное окно.'); return False
        return True

    def display_plan(self,plan,ids,missed,now,summary):
        self.wipe_plan(); self.last_plan=(plan,ids,missed,now)
        for n,(i,a,b) in enumerate(plan): self.plan_tree.insert('','end',values=(self.tasks[i]['name'],a.strftime(DATE_FMT),a.strftime('%H:%M'),b.strftime('%H:%M'),format_hours(int((b-a).total_seconds()//60))),tags=('even' if n%2 else 'odd',))
        for i in missed:
            t=self.tasks[i]; self.missed_tree.insert('','end',values=(t['name'],t['deadline'].strftime(DATE_FMT),format_hours(t['minutes'])))
        self.missed_label.configure(text=f'Не вмещается: {len(missed)}')
        self.summary.configure(text=summary)
        errors=verify_plan(self.tasks,self.slots,plan,ids,now); self.verify_label.configure(text='Проверка пройдена: пересечений нет, сроки и длительность соблюдены.' if not errors else 'Ошибка: '+'; '.join(errors),fg=GREEN if not errors else RED)
        self.export_btn.state(['!disabled']); self.check_btn.state(['!disabled']); self.status.set('Расписание построено.')

    def calculate(self,algorithm):
        if not self.ready(): return
        now=datetime.now()
        try: plan,ids,missed=schedule(self.tasks,self.slots,algorithm,now)
        except ValueError as ex: self.fail(str(ex)); return
        name='Оптимальный' if algorithm=='optimal' else 'Жадный'
        summary=f'{name}: {len(ids)} из {len(self.tasks)} задач  ·  {format_hours(sum(self.tasks[i]["minutes"] for i in ids))}'
        self.display_plan(plan,ids,missed,now,summary)

    def compare(self):
        if not self.ready(): return
        now=datetime.now()
        try:
            _,g,_=schedule(self.tasks,self.slots,'greedy',now); plan,ids,missed=schedule(self.tasks,self.slots,'optimal',now)
        except ValueError as ex: self.fail(str(ex)); return
        summary=f'Жадный: {len(g)}/{len(self.tasks)}  ·  Оптимальный: {len(ids)}/{len(self.tasks)}  ·  Показан оптимальный план'
        self.display_plan(plan,ids,missed,now,summary)

    def check(self):
        if not self.last_plan: self.fail('Сначала постройте расписание.'); return
        plan,ids,_,now=self.last_plan; issues=verify_plan(self.tasks,self.slots,plan,ids,now)
        if issues: self.fail('\n'.join(issues))
        else: messagebox.showinfo('Проверка пройдена','Пересечений нет.\nДедлайны соблюдены.\nКаждый интервал находится в свободном окне.\nДлительность соответствует заданной.',parent=self.root)

    def export(self):
        if not self.last_plan: return
        path=filedialog.asksaveasfilename(parent=self.root,title='Экспорт расписания',defaultextension='.csv',initialfile='Расписание.csv',filetypes=[('CSV','*.csv')])
        if not path: return
        plan,_,missed,_=self.last_plan
        try: export_csv(path,self.tasks,plan,missed)
        except OSError as ex: self.fail(f'Не удалось сохранить CSV: {ex}'); return
        self.status.set('Расписание сохранено: '+Path(path).name)

    def save(self):
        path=self.path or filedialog.asksaveasfilename(parent=self.root,title='Сохранить проект',defaultextension='.json',initialfile='Мой_учебный_план.json',filetypes=[('Проект планировщика','*.json')])
        if not path: return False
        try: save_project(path,self.tasks,self.slots)
        except (OSError,ValueError) as ex: self.fail(f'Не удалось сохранить проект: {ex}'); return False
        self.path=path; self.dirty=False; self.update_title(); self.status.set('Проект сохранен: '+Path(path).name); return True

    def confirm_change(self):
        if not self.dirty: return True
        answer=messagebox.askyesnocancel('Несохраненные изменения','Сохранить текущий проект перед продолжением?',parent=self.root)
        if answer is None: return False
        return self.save() if answer else True

    def open(self):
        if not self.confirm_change(): return
        path=filedialog.askopenfilename(parent=self.root,title='Открыть проект',filetypes=[('Проект планировщика','*.json')])
        if not path: return
        try: tasks,slots=load_project(path)
        except (OSError,ValueError) as ex: self.fail(str(ex)); return
        self.tasks,self.slots=tasks,slots; self.path=path; self.dirty=False; self.reset_task(); self.reset_slot(True); self.refresh(); self.nb.select(self.task_tab); self.status.set('Проект открыт.')

    def clear(self):
        if not self.confirm_change(): return
        self.tasks=[]; self.slots=[]; self.path=None; self.dirty=False; self.reset_task(); self.reset_slot(True); self.refresh(); self.nb.select(self.task_tab); self.status.set('Данные очищены.')

    def load_demo(self,n):
        if not self.confirm_change(): return
        self.path=None; self.dirty=False; self.tasks,self.slots=demo_data(n); self.reset_task(); self.reset_slot(True); self.refresh(); self.nb.select(self.task_tab); self.status.set('Демонстрационный сценарий загружен.')

    def on_close(self):
        if self.confirm_change(): self.root.destroy()


if __name__=='__main__':
    root=tk.Tk(); app=PlannerApp(root); root.mainloop()
