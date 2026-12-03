# Raport jakości odpowiedzi KrillionSolver

## Co powodowało problem

Odtworzyłem „Name something you wear on your head.” na bazie użytkownika przed zmianami. Osiem zapisanych propozycji AI zaczynało się od **Hat, Helmet, Hairband**. W archiwum brakowało bezpośredniego pytania o nakrycia głowy. Istniała też druga lista dla wariantu OCR zawierającego znak ■. Obie pochodziły z GPT‑OSS 120B.

| Element audytu | Ustalenie |
| --- | --- |
| Konfiguracja i wywołanie API | Aplikacja odczytała `GROQ_MODEL=openai/gpt-oss-120b` z projektowego `.env`. Sprawdziłem zgodność używanego klucza z plikiem bez wypisywania wartości. Wiadomość systemowa była wysyłana poprawnie. W nowych pomiarach porównałem również identyfikator modelu z odpowiedzi dostawcy. |
| Poprzedni prompt i parametry | Krótka instrukcja zawierała dwa przykłady i ogólną zasadę rzadkości. Temperatura wynosiła 0,55, reasoning effort `low`, limit końcowy 720 tokenów. Sam pomiar nie pozwala przypisać problemu temperaturze. |
| Ranking | Każda niesprawdzona odpowiedź AI miała ten sam priorytet źródła. Rozstrzygała pozycja nadana przez model. Nowa pozycja 0 mogła wyprzedzić poprzednią dobrą pozycję 1. |
| Cache | Odczyt ignorował model i wersję strategii. Obecność dowolnej predykcji mogła zatrzymać poszukiwanie lepszych odpowiedzi. |
| Kontekst i klasyfikacja | Do Groq trafiały przykłady z archiwum, lecz brakowało lokalnej klasyfikacji, pełnej historii ocen danego pytania i oceny dotychczasowego lidera przy rozszerzaniu. |
| Baza i filtry | Filtr litery i deduplikacja zachowywały „Hat”, które spełniało wymagania formalne. Nie wykrywały jego oczywistości. Dopasowanie tekstowe potrafiło z kolei zamienić „dessert” na „desert” i wskazać „Pinnacles Desert”. |

## Obecne działanie

1. **Klasyfikacja i generowanie.** Lokalny klasyfikator ustala temat i osobno oznacza ograniczenia literowe. Groq otrzymuje strategię dla tematu, przykłady oczywistych i pomijanych odpowiedzi, ograniczoną próbkę archiwum oraz rozkład rzeczywistych wyników dla tego pytania. W trybie rozszerzania otrzymuje również liderów i ich oceny jakościowe. Jedno zwykłe wywołanie generuje do ośmiu nazw. Przykłady z promptu służą do kierowania generowaniem i oceny kandydatów. Lokalne wyszukiwanie nie dopisuje ich do listy odpowiedzi.
2. **Niezależny ranking.** Dla sprawdzonych par liczą się historia i średnia rzeczywistych prób. Dla pozostałych liczą się m.in. zgodność zakresu, punkty z dokładnego dopasowania archiwalnego, kontekstowa oczywistość, konkretny wariant ogólnej nazwy oraz podobieństwo do dobrych i słabych wyników. Wektory nazw porównywane są partiami, gdy istnieją rozegrania dla danego pytania. Przy braku dowodów ocena pozostaje niepewna. Pierwszeństwo przy remisie zachowuje dotychczasowy kandydat.
3. **Archiwum.** Indeks nazw pozwala sprawdzić również propozycje AI poza pierwszą stroną odpowiedzi. Przykłady z węższego pytania zachowują informację o pochodzeniu. Szeroka wspólna dziedzina, np. geografia, nie wystarcza do promowania doliny jako wulkanu. Poprawione zakresy obejmują m.in. desery, kompozytorów, postacie Marvel, gry i stolice państw.
4. **Generate Rarer Answers.** Dotychczasowa lista zostaje w oknie. Silnik wyklucza nazwy już widoczne, odrzucenia oraz odpowiedzi ze średnią do 60 punktów z nowej generacji. Po odpowiedzi Groq ponownie ocenia połączoną pulę. Gracz może nadal zobaczyć swój wcześniejszy wynik 60 i zarejestrować kolejną próbę.
5. **Cache i diagnostyka.** Nowy cache w SQLite rozróżnia pytanie, model, wersję strategii i skrót instrukcji. Zarejestrowane wyniki mają osobne źródło. `solver.log` zawiera pytanie, temat, dopasowania, kandydatów przed i po filtrach, końcowy ranking ze źródłami, powód wyboru i czasy etapów. Źródło widoczne w oknie rozróżnia propozycję nową i pobraną z cache.
6. **Budżet.** Normalne żądanie używa temperatury 0,6, `reasoning_effort=low`, do 1024 tokenów odpowiedzi i wyłączonych automatycznych ponowień SDK. Limit obejmuje całe serializowane żądanie, do 6600 bajtów w konserwatywnej reprezentacji JSON. Po 413 następuje jedna krótsza próba z limitem 2300 bajtów i 440 tokenów odpowiedzi. Obsługa 429 uwzględnia `Retry-After`. Groq wymienia oba modele w tabeli limitów darmowego planu. [Limity Groq](https://console.groq.com/docs/rate-limits)

## Próba z rzeczywistym Groq

Trzy udane wywołania obejmowały dwa publiczne pytania. Automatyczna kontrola dostępu zablokowała test wysyłający lokalne przykłady z archiwum. Test sieciowy przeprowadziłem na pustej bazie. Zawartość żądania z archiwum, historią wyników i wykluczeniami sprawdziłem lokalnie z podstawionym klientem API.

| Pytanie i model | Pierwsza nazwa zwrócona przez Groq | Lider po zastosowaniu końcowego rankingu do zapisanej listy | Wywołanie łącznie | Ponowny odczyt z cache testowego |
| --- | --- | --- | ---: | ---: |
| Nakrycie głowy, 120B | Balaclava | **Balaclava** | 1167 ms | 4,0 ms |
| Co mieści się w kieszeni, 20B | Pocketknife | **Keychain** | 213 ms | 6,5 ms |
| Co mieści się w kieszeni, 120B | Pocketknife | **Miniature compass** | 368 ms | 14,4 ms |

Dla głowy 120B podał także Fez, Tricorne, Shower Cap, Sleep Bonnet, Welding Mask, Fascinator i Pith Helmet. Pytanie o kieszeń nie miało przykładowej listy odpowiedzi w instrukcji generowania. W obu listach odpowiedź powtarzająca nazwę pojemnika była pierwsza. Końcowy ranking obniża taki przypadek przy remisie między niesprawdzonymi odpowiedziami. Tę regułę sprawdziłem przez odtworzenie otrzymanych list. Jakościowo „Miniature compass” wydaje się mniej oczywiste od „Keychain”. Jedno wspólne pytanie to mała próba do oceny przewagi modelu. Zachowałem skonfigurowany 120B.

Szesnaście rzeczywiście otrzymanych nazw 120B dla tych dwóch pytań zapisałem w bieżącym cache jako niesprawdzone AI. Dla obu pytań lokalne przykłady i historia były puste również w docelowej bazie. Odczyt przez zwykłą funkcję wyszukiwania potwierdził liderów z tabeli.

## Sprawdzenie jakości i regresji

Przeszły **23 testy**, w tym klasyfikacja i uczenie dla **31 pytań**, pełna ścieżka przycisku w oknie Qt, zachowanie lidera, źródła, odrzucenia, cache, limity żądań i spóźniona odpowiedź AI. Testy OCR obejmowały trzy rzeczywiste zrzuty w trzech skalach, wielowierszowe pytanie i odtworzenie przejścia między ekranami. W sekwencji menu–pytanie–wyniki nastąpił jeden odczyt OCR.

Dodatkowo na prywatnej kopii pełnego archiwum odtworzyłem celowo trudne listy. Każda zawierała oczywisty pierwszy wybór, dwie rozpoznawalne alternatywy i kontrolę spoza kategorii lub o wątpliwej akceptacji. **W 0/31 przypadków kontrola została liderem. W 3/31 wygrała odpowiedź oznaczona w zestawie jako oczywista** — Moby-Dick, Wolf lub Tudor. Te liczby opisują ten konkretny test. Rozgrywki potrzebne do pomiaru częstości Deep Cut i Rejected pozostają do zebrania. Część przykładów jest wspólna z instrukcją użytkownika.

| Pytanie | Przed zmianą w rzeczywistej bazie | Po zmianie | Rodzaj porównania |
| --- | --- | --- | --- |
| Co nosisz na głowie | Hat, Helmet, Hairband | Balaclava, Fez, Tricorne | Poprzedni cache oraz nowe rzeczywiste Groq |
| Co jest na przyjęciu urodzinowym | Piñata | Cake Server | Archiwum oraz odtworzona pula AI |
| Stolica państwa | Ngerulmud | Ngerulmud | Lokalny lider zachowany po rozszerzeniu |
| Deser | Pinnacles Desert | Mock apple pie | Rzeczywiste lokalne wyszukiwanie |
| Supermoc | Pusta lista lokalna | Psychometry | Nowa pula lokalna wzbogacona kontrolowaną listą AI |
| Pierwiastek będący gazem w temperaturze pokojowej | Pusta lista lokalna | Fluorine | Rzeczywiste lokalne wyszukiwanie |

Na docelowej bazie otwarcie gotowego indeksu zajęło 233 ms. Dla 31 pytań mediana wyszukiwania wyniosła 8,1 ms przy pierwszym przejściu, następnie 4,5 i 13,7 ms. Maksimum w trzech przejściach wyniosło 30,1 ms. W osobnym teście na świeżej kopii bazy mediana wyniosła 41,9 ms, maksimum 162,1 ms. Na dostarczonym zrzucie OCR odczytał „Name a horror movie.” w 1443 ms przy pierwszym wywołaniu i w 572 oraz 461 ms po rozgrzaniu. Te pomiary zależą od obciążenia komputera.

Surowe wyniki są dostępne w plikach z tej sesji. [Pomiar przed zmianami](backups/pre-ranking-20261124-233610/baseline.json) · [Pełne 31 porównań offline](backups/pre-ranking-20261124-233610/replay.json) · [Odpowiedzi Groq w chwili wywołania](backups/pre-ranking-20261124-233610/live-comparison.json) · [Czasy lokalne i OCR](backups/pre-ranking-20261124-233610/timings.json)

## Dane, granice oceny i pliki

Kopia sprzed zmian znajduje się w `backups/pre-ranking-20261124-233610`. Porównanie objęło **1 723 073** oryginalne wiersze archiwum, **99** rzeczywistych obserwacji i **40** wpisów poprzedniego cache. Oryginalne wiersze archiwum miały identyczny skrót SHA-256. Wszystkie wcześniejsze obserwacje, embeddingi, pytania i predykcje występują w aktualnej bazie bez zmian. Kontrola SQLite zwróciła `ok`.

Ranking wykorzystuje jakościowe przedziały i zachowuje informację o niepewności. Może pozostawić oczywistą odpowiedź na czele nieznanej kategorii lub nie rozpoznać zmyślonej nazwy. Sprawdzane lokalnie warunki obejmują m.in. literę, obsługiwane wymagania długości i listę gazów dla konkretnego pytania. Pełna walidacja dowolnego członkostwa kategorii wymaga danych dziedzinowych. Nowy indeks nazw powiększył SQLite o około 43 MB.

| Pliki | Zmiana |
| --- | --- |
| `answer_strategy.py`, `candidate_ranking.py` | Klasyfikacja, prompty, priorytety jakościowe i diagnostyka |
| `ai_engine.py`, `solver.py`, `question_rules.py` | Generowanie, ograniczony kontekst, wyszukiwanie i kontrola zgodności |
| `database.py`, `krillion.db` | Wersjonowany cache, odczyt rzeczywistych wyników, indeks nazw |
| `main.py` | Integracja rankingu, tryb rozszerzania, pochodzenie i uzasadnienie |
| `tests/test_solver.py`, `tests/test_answer_quality.py`, `tests/quality_cases.json`, `tests/benchmark_quality.py` | Regresje, 31 przypadków i powtarzalny test offline |
| `README.md`, `RANKING_REPORT.md` | Instrukcja i raport |

Z katalogu projektu można uruchomić kolejno aplikację, testy regresji lub benchmark bez korzystania z API.

```powershell
.\.venv\Scripts\python.exe .\main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe .\tests\benchmark_quality.py
```
