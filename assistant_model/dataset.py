"""Training corpus for the local intent model.

The corpus is generated from hand-written RU/EN phrase cores plus
deterministic augmentation (wake-word prefix, polite suffix). It is not
web-scraped and contains no personal data. ``build_dataset`` is the single
source of truth for training; ``assistant_model/train.py`` consumes it.
"""
from __future__ import annotations

# intent -> {"ru": [...], "en": [...]}
INTENT_PHRASES: dict[str, dict[str, list[str]]] = {
    "greeting": {
        "ru": ["привет", "здравствуйте",
               "хай", "ку", "салют", "приветствую", "доброго дня", "здравствуй",
               "привет джарвис", "салют джарвис"],
        "en": ["hello", "hi", "hey", "greetings",
               "hello jarvis", "hi jarvis", "hey jarvis"],
    },
    "goodbye": {
        "ru": ["до свидания", "пока", "до встречи", "всего доброго", "прощай",
               "пока пока", "до свидания джарвис", "отключайся", "вырубись",
               "выходи", "заверши работу"],
        "en": ["goodbye", "bye", "see you later", "farewell", "bye bye",
               "goodbye jarvis", "shut down", "exit", "quit"],
    },
    "thanks": {
        "ru": ["спасибо", "большое спасибо", "спасибо большое", "благодарю",
               "спасибо тебе", "очень благодарен", "спасибо джарвис"],
        "en": ["thanks", "thank you", "thanks a lot", "thank you very much",
               "many thanks", "thanks jarvis"],
    },
    "how_are_you": {
        "ru": ["как дела", "как ты", "как настроение", "как жизнь",
               "как ты поживаешь", "что делаешь", "как проходит день"],
        "en": ["how are you", "how is it going", "how do you feel",
               "what are you doing", "how is your day going"],
    },
    "who_am_i": {
        "ru": ["кто ты", "расскажи о себе", "что ты такое", "ты кто",
               "представься", "кто ты такой", "расскажи кто ты"],
        "en": ["who are you", "tell me about yourself", "what are you",
               "introduce yourself", "who is jarvis"],
    },
    "capabilities": {
        "ru": ["что ты умеешь", "что ты можешь", "расскажи что ты умеешь",
               "какие у тебя функции", "что ты умеешь делать", "твои возможности",
               "чем ты можешь помочь"],
        "en": ["what can you do", "what are you able to do", "show me your abilities",
               "what features do you have", "how can you help me", "your capabilities"],
    },
    "help": {
        "ru": ["помоги", "помощь", "нужна помощь", "как пользоваться",
               "справка", "объясни как пользоваться", "что делать"],
        "en": ["help", "help me", "i need help", "how do i use this",
               "show help", "what should i do"],
    },
    "joke": {
        "ru": ["расскажи анекдот", "шутка", "анекдот", "рассмеши меня",
               "расскажи шутку", "что-нибудь смешное", "анекдот расскажи",
               "юмор", "расскажи что-нибудь смешное"],
        "en": ["tell me a joke", "make me laugh", "a joke please",
               "something funny", "tell a joke", "make me smile"],
    },
    "compliment": {
        "ru": ["сделай комплимент", "комплимент", "похвали меня", "скажи что-нибудь приятное",
               "назови комплимент", "сделай мне комплимент"],
        "en": ["make me a compliment", "give me a compliment", "praise me",
               "say something nice", "a compliment please"],
    },
    "time": {
        "ru": ["который час", "сколько времени", "текущее время", "какое время",
               "скажи время", "время сейчас", "поторый час", "сколько сейчас времени"],
        "en": ["what time is it", "current time", "tell me the time",
               "what is the time", "time now"],
    },
    "date": {
        "ru": ["какое сегодня число", "какая сегодня дата", "сегодняшняя дата",
               "какое число сегодня", "дата сегодня", "сегодня какая дата"],
        "en": ["what is today's date", "today's date", "what date is it today",
               "give me today's date"],
    },
    "weekday": {
        "ru": ["какой день недели", "сегодня какой день недели", "какой сегодня день",
               "день недели сегодня", "какой день недели сегодня"],
        "en": ["what day of the week is it", "which day of the week is today",
               "what day is it today"],
    },
    "year": {
        "ru": ["какой сейчас год", "текущий год", "в каком мы году", "какой год сейчас"],
        "en": ["what year is it", "current year", "which year are we in"],
    },
    "month": {
        "ru": ["какой сейчас месяц", "текущий месяц", "в каком месяце мы находимся",
               "какой месяц сейчас"],
        "en": ["what month is it", "current month", "which month are we in"],
    },
    "day_of_month": {
        "ru": ["какое сегодня число месяца", "которое сегодня число", "сегодня какого числа",
               "какое число"],
        "en": ["what day of the month is it", "which date is today",
               "what is today's number"],
    },
    "weather": {
        "ru": ["какая погода", "погода", "какая погода на улице", "прогноз погоды",
               "какая температура на улице", "погода сейчас", "будет ли дождь",
               "какая погода сегодня"],
        "en": ["what is the weather", "weather", "weather forecast",
               "what's the weather like", "is it raining", "current weather"],
    },
    "web_search": {
        "ru": ["найди про кошек", "поищи информацию про кошек", "найди что такое кванты",
               "расскажи про космос", "поищи в интернете про историю",
               "найди новости", "что такое фотосинтез", "кто такой айнштейн",
               "найди рецепт борща"],
        "en": ["search for cats", "look up quantum physics", "find information about history",
               "what is photosynthesis", "search the web for news",
               "find a recipe for borscht", "who was einstein"],
    },
    "open_site": {
        "ru": ["открой ютуб", "открой гугл", "запусти браузер ютуб",
               "открой github", "открой яндекс", "открой википедию",
               "открой вконтакте", "открой хабр", "открой ozon"],
        "en": ["open youtube", "open google", "open github", "open yandex",
               "open wikipedia", "open vk", "go to youtube", "open ozon"],
    },
    "read_page": {
        "ru": ["прочитай страницу https://example.com", "прочти https://example.com",
               "изучи страницу https://news.example.org/article",
               "прочитай https://ru.wikipedia.org/wiki/Кот"],
        "en": ["read this page https://example.com", "fetch https://example.com",
               "read https://news.example.org/article", "read the page https://example.com"],
    },
    "math": {
        "ru": ["сколько будет 12 плюс 5", "посчитай 12 плюс 5", "12 плюс 5",
               "сколько будет 7 умножить на 3", "вычисли 100 минус 25",
               "сколько будет 20 разделить на 4", "12 + 5", "7 * 3",
               "сколько будет 15 минус 4", "посчитай 8 умножить на 6"],
        "en": ["what is 12 plus 5", "calculate 7 times 3", "what is 100 minus 25",
               "compute 20 divided by 4", "12 + 5", "7 * 3",
               "what is 15 minus 4", "calculate 8 times 6"],
    },
    "percent": {
        "ru": ["сколько процентов 20 от 50", "20 процентов от 50", "найди 30 процентов от 200",
               "сколько будет 15 процентов от 80", "вычисли 10 процентов от 1000"],
        "en": ["what is 20 percent of 50", "20 percent of 50",
               "find 30 percent of 200", "calculate 15 percent of 80",
               "what is 10 percent of 1000"],
    },
    "convert_length": {
        "ru": ["переведи 5 километров в мили", "5 км в мили", "переведи 10 миль в километры",
               "сколько метров в 3 километрах", "переведи 100 метров в футы",
               "конвертируй 2 километра в мили"],
        "en": ["convert 5 kilometers to miles", "5 km to miles",
               "convert 10 miles to kilometers", "how many meters in 3 kilometers",
               "convert 100 meters to feet", "km to miles 5"],
    },
    "convert_temperature": {
        "ru": ["переведи 20 градусов цельсия в фаренгейты", "20 цельсия в фаренгейты",
               "переведи 68 фаренгейтов в цельсия", "сколько фаренгейтов в 0 градусах",
               "конвертируй 30 градусов цельсия"],
        "en": ["convert 20 celsius to fahrenheit", "20 celsius to fahrenheit",
               "convert 68 fahrenheit to celsius", "how many fahrenheit is 0 celsius",
               "celsius to fahrenheit 30"],
    },
    "convert_weight": {
        "ru": ["переведи 10 килограмм в фунты", "10 кг в фунты", "переведи 5 фунтов в килограммы",
               "конвертируй 2 килограмма в граммы", "сколько граммов в 3 килограммах"],
        "en": ["convert 10 kilograms to pounds", "10 kg to pounds",
               "convert 5 pounds to kilograms", "convert 2 kilograms to grams",
               "how many grams in 3 kilograms"],
    },
    "system_info": {
        "ru": ["какая у тебя система", "расскажи о системе", "какая операционная система",
               "какая у меня система", "информация о системе", "какой процессор"],
        "en": ["what system are you running", "tell me about the system",
               "which operating system", "system information", "what processor"],
    },
    "python_version": {
        "ru": ["какая версия python", "версия питона", "какой python установлен",
               "расскажи версию python"],
        "en": ["what python version", "python version", "which python is installed"],
    },
    "version": {
        "ru": ["какая у тебя версия", "версия джарвиса", "твоя версия", "какая версия программы"],
        "en": ["what is your version", "jarvis version", "your version",
               "what version are you"],
    },
    "assistant_name": {
        "ru": ["как тебя зовут", "твоё имя", "как ты зовешься", "какое у тебя имя"],
        "en": ["what is your name", "your name", "who are you called"],
    },
    "creator": {
        "ru": ["кто тебя создал", "кто твой разработчик", "кто сделал тебя",
               "твой создатель", "кто автор"],
        "en": ["who created you", "who is your developer", "who made you",
               "your creator", "who is the author"],
    },
    "origin": {
        "ru": ["откуда ты", "где ты живешь", "ты из интернета", "ты программа",
               "ты человек или робот", "ты настоящий человек"],
        "en": ["where are you from", "where do you live", "are you from the internet",
               "are you a person or a robot", "are you human"],
    },
    "language": {
        "ru": ["какие языки ты знаешь", "на каких языках ты говоришь", "ты знаешь английский",
               "какие языки поддерживаются"],
        "en": ["which languages do you know", "what languages do you speak",
               "do you know russian", "which languages are supported"],
    },
    "goodnight": {
        "ru": ["спокойной ночи", "доброй ночи", "ночи", "спокойной ночи джарвис",
               "до завтра", "отдыхай"],
        "en": ["good night", "goodnight", "night night", "see you tomorrow",
               "good night jarvis"],
    },
    "good_morning": {
        "ru": ["доброе утро", "доброго утра", "утро", "доброе утро джарвис",
               "с добрым утром"],
        "en": ["good morning", "morning", "good morning jarvis"],
    },
    "good_evening": {
        "ru": ["добрый вечер", "доброго вечера", "вечер", "добрый вечер джарвис"],
        "en": ["good evening", "evening", "good evening jarvis"],
    },
    "assistant_age": {
        "ru": ["сколько тебе лет", "твой возраст", "какой у тебя возраст",
               "сколько лет программе"],
        "en": ["how old are you", "your age", "what is your age"],
    },
    "mood": {
        "ru": ["какое у тебя настроение", "ты счастлив", "ты грустишь",
               "каким настроением ты живешь", "ты в хорошем настроении"],
        "en": ["what is your mood", "are you happy", "are you sad",
               "how do you feel today", "are you in a good mood"],
    },
    "random_number": {
        "ru": ["дай случайное число", "случайное число", "выбери число", "рандомное число",
               "случайное число от 1 до 10", "придумай число"],
        "en": ["give me a random number", "random number", "pick a number",
               "a random number please", "random number from 1 to 10"],
    },
    "coin_flip": {
        "ru": ["подбрось монетку", "орёл или решка", "брось монетку",
               "монетка орёл решка"],
        "en": ["flip a coin", "heads or tails", "toss a coin", "coin flip"],
    },
    "rock_paper_scissors": {
        "ru": ["давай камень ножницы бумага", "играй камень ножницы бумага",
               "камень ножницы бумага", "я выбираю камень", "я выбираю бумагу",
               "я выбираю ножницы"],
        "en": ["let's play rock paper scissors", "rock paper scissors",
               "i choose rock", "i choose paper", "i choose scissors"],
    },
}

_EXTRA_PHRASES: dict[str, dict[str, list[str]]] = {
    "greeting": {"ru": ["доброго времени суток", "здравствуйте, джарвис", "привет, как дела", "добрый день, джарвис", "хай, джарвис"],
                 "en": ["hi there", "hello there", "greetings jarvis", "good evening jarvis"]},
    "goodbye": {"ru": ["бывай", "увидимся", "всего хорошего", "до связи", "отключай джарвис"],
                "en": ["see you", "catch you later", "goodbye for now", "turn off"]},
    "thanks": {"ru": ["большое тебе спасибо", "благодарю тебя", "спасибочки", "огромное спасибо"],
               "en": ["cheers", "i appreciate it", "thank you so much"]},
    "how_are_you": {"ru": ["как поживаешь", "что нового", "как ты себя чувствуешь", "как дела у тебя"],
                    "en": ["how have you been", "what is new", "how are things"]},
    "who_am_i": {"ru": ["ты умеешь говорить о себе", "расскажи о себе чуть подробнее", "кто такой джарвис"],
                 "en": ["describe yourself", "what kind of assistant are you"]},
    "capabilities": {"ru": ["расскажи, что ты можешь", "список твоих умений", "какие команды ты понимаешь",
                            "что ты умеешь ещё"],
                     "en": ["list your abilities", "what commands do you understand", "what else can you do"]},
    "help": {"ru": ["нужна твоя помощь", "помоги мне", "расскажи, как пользоваться тобой", "я не понимаю, как обращаться"],
             "en": ["i need your help", "can you help me", "explain how to use you"]},
    "joke": {"ru": ["рассмеши", "только не про программистов", "ещё анекдот", "расскажи смешное"],
             "en": ["make me laugh please", "another joke", "tell me something funny please"]},
    "compliment": {"ru": ["скажи комплимент", "комплимент, пожалуйста", "похвали меня, пожалуйста"],
                   "en": ["compliment me", "give me praise", "say something nice please"]},
    "time": {"ru": ["сколько сейчас", "время", "назови время", "который час сейчас"],
             "en": ["tell the time", "time please", "what is the current time"]},
    "date": {"ru": ["какая дата", "сегодняшняя дата", "сегодня число", "какая сегодня дата"],
             "en": ["what is the date", "give me the date", "today's date please"]},
    "weekday": {"ru": ["какой день недели сегодня", "сегодня понедельник", "день недели"],
                "en": ["what day is it", "which weekday is it", "today's weekday"]},
    "year": {"ru": ["какой год сейчас", "текущий год", "мы в каком году"],
             "en": ["what is the year", "tell me the year", "which year is this"]},
    "month": {"ru": ["какой месяц сейчас", "текущий месяц", "в каком месяце мы"],
              "en": ["what is the month", "tell me the month", "which month is it"]},
    "day_of_month": {"ru": ["сегодня какое число", "какое сегодня число месяца", "число месяца"],
                     "en": ["what is today's date number", "which day of the month"]},
    "weather": {"ru": ["какая погода будет", "прогноз на сегодня", "погода на улице сейчас", "дождь сегодня будет"],
                "en": ["weather today", "is it sunny", "what is the forecast", "temperature outside"]},
    "web_search": {"ru": ["найди про собак", "поищи про квантовые компьютеры", "расскажи про луну", "найди про планету марс"],
                   "en": ["search for dogs", "look up the moon", "find information about mars", "search quantum computers"]},
    "open_site": {"ru": ["открой ютуб, пожалуйста", "запусти гугл", "открой сайт github", "перейди на ютуб"],
                  "en": ["launch youtube", "open the google website", "go to github", "open wikipedia please"]},
    "read_page": {"ru": ["прочитай https://example.org", "прочти статью https://example.org/news"],
                  "en": ["read https://example.org", "fetch the page https://example.org"]},
    "math": {"ru": ["посчитай 9 плюс 8", "сколько будет 50 минус 20", "вычисли 6 умножить на 7", "сколько будет 36 разделить на 6"],
             "en": ["calculate 9 plus 8", "what is 50 minus 20", "compute 6 times 7", "what is 36 divided by 6"]},
    "percent": {"ru": ["25 процентов от 400", "сколько будет 50 процентов от 120", "найди 5 процентов от 200"],
                "en": ["25 percent of 400", "what is 50 percent of 120", "find 5 percent of 200"]},
    "convert_length": {"ru": ["переведи 3 километра в мили", "сколько миль в 10 километрах", "1000 метров в километры"],
                       "en": ["convert 3 kilometers to miles", "how many miles in 10 km", "100 meters to feet"]},
    "convert_temperature": {"ru": ["переведи 100 градусов цельсия в фаренгейты", "0 цельсия в фаренгейты", "переведи 32 фаренгейта в цельсия"],
                            "en": ["convert 100 celsius to fahrenheit", "32 fahrenheit to celsius", "0 celsius to fahrenheit"]},
    "convert_weight": {"ru": ["переведи 1 килограмм в граммы", "сколько фунтов в 10 килограммах", "переведи 20 фунтов в килограммы"],
                       "en": ["convert 1 kilogram to grams", "how many pounds in 10 kilograms", "20 pounds to kilograms"]},
    "system_info": {"ru": ["расскажи про систему", "какая у меня операционка", "информация о компьютере"],
                    "en": ["tell me the system info", "what operating system am i using", "computer information"]},
    "python_version": {"ru": ["какая версия питон", "узнай версию python", "питон какая версия"],
                       "en": ["tell me the python version", "which python version is installed"]},
    "version": {"ru": ["твоя версия программы", "какая версия джарвиса", "узнай версию"],
                "en": ["tell me your version", "which version of jarvis", "version please"]},
    "assistant_name": {"ru": ["как тебя зовут, джарвис", "твое имя", "как обращаться к тебе"],
                       "en": ["what should i call you", "your name please", "what do you call yourself"]},
    "creator": {"ru": ["кто тебя создал, джарвис", "кто автор джарвиса", "разработчик кто"],
                "en": ["who is your creator", "who built you", "developer of jarvis"]},
    "origin": {"ru": ["откуда ты взялся", "ты из облака", "ты локальная программа", "где ты обитаешь"],
               "en": ["where do you come from", "are you local", "are you a cloud service"]},
    "language": {"ru": ["ты понимаешь английский", "на каком языке ты говоришь", "переведи на английский"],
                 "en": ["do you speak english", "what languages are supported", "which language do you use"]},
    "goodnight": {"ru": ["спокойной ночи, джарвис", "доброй ночи, сэр", "ночи, джарвис"],
                  "en": ["goodnight jarvis", "sleep well", "night"]},
    "good_morning": {"ru": ["с добрым утром, джарвис", "доброго утра", "утро, джарвис"],
                    "en": ["good morning jarvis", "morning jarvis"]},
    "good_evening": {"ru": ["доброго вечера, джарвис", "вечер, джарвис"],
                    "en": ["good evening jarvis", "evening jarvis"]},
    "assistant_age": {"ru": ["сколько тебе лет, джарвис", "твой возраст, сколько", "ты старый"],
                     "en": ["how old is jarvis", "what is your age jarvis"]},
    "mood": {"ru": ["ты в каком настроении", "настроение у тебя хорошее", "ты грустный"],
             "en": ["how is your mood", "are you in a good mood today", "your mood"]},
    "random_number": {"ru": ["дай случайное число от 1 до 100", "выбери случайное число", "случайное число 1 до 20"],
                      "en": ["pick a random number", "random number 1 to 20", "give a random number"]},
    "coin_flip": {"ru": ["брось монетку, пожалуйста", "орёл или решка, джарвис", "подбрось монетку, пожалуйста"],
                  "en": ["toss a coin please", "heads or tails please", "flip the coin"]},
    "rock_paper_scissors": {"ru": ["играем камень ножницы бумага", "камень ножницы бумага, джарвис", "я беру камень"],
                            "en": ["play rock paper scissors", "rock paper scissors jarvis", "i pick scissors"]},

    "remember_note": {
        "ru": ["запомни, что я люблю кофе", "запомни про погоду", "запомни, что мой день рождения 1 января",
               "сохрани, что я люблю кофе", "запомни про работу", "запомни это"],
        "en": ["remember that I like coffee", "remember about the weather", "remember my birthday",
               "save that I like coffee", "remember this"],
    },
    "recall_note": {
        "ru": ["что я говорил про кофе", "вспомни про погоду", "что я помнил про работу",
               "расскажи, что я говорил про кофе", "вспомни, что я говорил"],
        "en": ["what did I say about coffee", "remember about the weather",
               "what did I tell you about work", "recall what I said"],
    },
    "list_notes": {
        "ru": ["какие у тебя заметки", "покажи мои заметки", "перечисли заметки",
               "какие заметки ты помнишь"],
        "en": ["what notes do you have", "show my notes", "list my notes"],
    },
    "forget_note": {
        "ru": ["забудь про кофе", "удали заметку про погоду", "забудь это",
               "сотри заметку про работу"],
        "en": ["forget about coffee", "delete the note about weather", "forget this"],
    },
    "run_tests": {
        "ru": ["запусти тесты", "проверь тесты", "прогони тесты",
               "запусти все тесты", "проверь, что тесты проходят",
               "запусти тесты модуля tests.test_notes"],
        "en": ["run the tests", "run tests", "check the tests",
               "run the test suite", "run tests for module tests.test_notes"],
    },
    "show_file": {
        "ru": ["покажи файл brain.py", "покажи содержимое файла config.json",
               "прочитай файл desktop/skills.py", "открой файл brain.py"],
        "en": ["show me the file brain.py", "read the file config.json",
               "show file desktop/skills.py", "open file brain.py"],
    },
    "search_code": {
        "ru": ["найди в коде try_skill", "поищи в коде load_default",
               "найди в проекте слово weather", "найди в коде run_tests"],
        "en": ["search the code for try_skill", "find load_default in the code",
               "search code for weather", "look for run_tests in the code"],
    },
    "list_files": {
        "ru": ["какие файлы в проекте", "покажи файлы проекта", "перечисли файлы",
               "какие файлы в папке desktop", "покажи файлы с расширением py"],
        "en": ["list the project files", "show project files",
               "what files are in the project", "list files in the desktop folder"],
    },
    "create_file": {
        "ru": ["создай файл notes.txt", "создай файл hello.py с текстом привет",
               "создай новый файл", "создай файл data.txt с текстом привет мир"],
        "en": ["create a file notes.txt", "create file hello.py with content hello",
               "make a new file", "create file data.txt with content hello world"],
    },
    "patch_file": {
        "ru": ["в файле brain.py замени старое на новое",
               "замени в файле config.json значение",
               "в файле desktop/skills.py замени hello на hi"],
        "en": ["patch file brain.py", "replace text in file config.json",
               "in file desktop/skills.py replace hello with hi"],
    },
    "speak_text": {
        # Payload words are deliberately neutral: the verbs are the signal,
        # and payloads like "привет" would pull this centroid toward greeting.
        "ru": ["расскажи вслух программа", "озвучь это", "произнеси окно",
               "скажи вслух стол", "расскажи вслух", "озвучь машина"],
        "en": ["speak aloud window", "say aloud table", "read aloud door",
               "voice this", "speak aloud"],
    },
    "voice_status": {
        "ru": ["какой у тебя голос", "работает ли озвучка",
               "есть ли у тебя голос", "как ты говоришь",
               "расскажи про свой голос"],
        "en": ["what is your voice", "does your voice work",
               "do you have a voice", "how do you speak",
               "tell me about your voice"],
    },
    "git_status": {
        "ru": ["статус репозитория", "покажи статус git", "что изменилось в проекте",
               "статус git", "покажи изменения в проекте"],
        "en": ["git status", "show repository status", "what changed in the project",
               "show git status"],
    },
    "git_log": {
        "ru": ["последние коммиты", "покажи историю коммитов", "последние 5 коммитов",
               "история git", "покажи последние коммиты"],
        "en": ["show recent commits", "last 5 commits", "git history",
               "recent commits", "show last 5 commits"],
    },
    "remind": {
        "ru": ["напомни через 5 минут позвонить маме", "напомни мне через 10 минут",
               "напомни через 1 час купить молоко", "напомни через 30 секунд"],
        "en": ["remind me in 5 minutes to call mom", "remind me in 10 minutes",
               "remind me in 1 hour to buy milk"],
    },
    "timer": {
        "ru": ["таймер на 5 минут", "поставь таймер на 10 минут", "таймер на 1 час"],
        "en": ["set a timer for 5 minutes", "timer for 10 minutes",
               "start a timer for 1 hour"],
    },
    "list_reminders": {
        "ru": ["какие у меня напоминания", "покажи напоминания", "список напоминаний"],
        "en": ["what reminders do I have", "show my reminders", "list reminders"],
    },
    "repeat": {
        "ru": ["повтори", "повтори последнее", "скажи ещё раз", "повтори ответ"],
        "en": ["repeat", "repeat that", "say that again", "repeat the answer"],
    },
}
for _intent, _by_language in _EXTRA_PHRASES.items():
    for _language, _cores in _by_language.items():
        INTENT_PHRASES.setdefault(_intent, {}).setdefault(_language, []).extend(_cores)


INTENTS = list(INTENT_PHRASES)


def _augment(core: str, language: str, index: int) -> list[str]:
    """Deterministic variants: plain, wake-word prefix, polite suffix."""
    variants = [core]
    if index % 2 == 0:
        variants.append(f"{'джарвис' if language == 'ru' else 'jarvis'}, {core}")
    if index % 3 == 1:
        variants.append(f"{core}{' пожалуйста' if language == 'ru' else ' please'}")
    return variants


def build_dataset() -> list[tuple[str, str]]:
    """Return ``(utterance, intent)`` pairs; duplicates are removed."""
    seen: set[str] = set()
    dataset: list[tuple[str, str]] = []
    for intent, by_language in INTENT_PHRASES.items():
        for language, cores in by_language.items():
            for index, core in enumerate(cores):
                for variant in _augment(core, language, index):
                    key = variant.lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    dataset.append((variant, intent))
    return dataset
