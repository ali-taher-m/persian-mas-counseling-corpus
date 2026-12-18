"""
Session Policy Controller.

Governance layer between the Support Panel and Primary Counselor enforcing
four-phase clinical progression, Maslow triage, and consensus-gated termination.
"""

import re
from typing import Dict, List, Optional


class SessionPolicyController:
    """Four-phase stage-gated finite-state Session Policy Controller (MIN=5, MAX=7)."""

    # Maximum session rounds
    MAX_ROUNDS = 7

    # Extended-horizon technique cooldown window (W)
    TECHNIQUE_COOLDOWN = 3

    # Per-round clinical directive and Maslow triage policy specification
    ROUND_POLICY = {
        1: {
            "goal": "همدلی و تریاژ",
            "goal_en": "empathy_and_triage",
            "allow_technique": False,
            "counselor_directive": (
                "🎯 هدف این راند: همدلی گرم و صمیمانه و تریاژ بالینی (هرم مازلو)\n"
                "- همدلی گرم و خودمانی: با کلماتی کاملاً گرم، صمیمی، دلسوزانه و خودمانی حس و بار رنج مراجع را درک و اعتباریابی کنید (مثلاً: «می‌فهمم چی می‌گی...»، «کاملاً حق داری که دلت شور بزنه...»، «واقعاً سخته که آدم حس کنه تنهاست و کسی حالشو نمی‌فهمه...»). از کلمات خشک، اداری و کتابی مثل «تجربه فشار عاطفی شدید» یا «اتخاذ تصمیم سرنوشت‌ساز» اکیداً دوری کنید.\n"
                "- تریاژ بالینی: اگر مراجع با درد حاد جسمی (مانند دندان‌درد، تب و بیماری)، مشکل حاد سلامت کودک (مانند امتناع از غذا) یا بحران فوری مالی/عملی (مانند بدهی سنگین، توقیف بار در گمرک) مواجه است: حتماً ابتدا درد و اضطراب او را با مهربانی بپذیرید، ارجاع تخصصی فوری (دندانپزشک، متخصص اطفال، مشاور مالی/حقوقی) بدهید و ۱ اقدام عملی ملموس و آرام‌بخش اولیه ارائه کنید، قبل از هرگونه ریشه‌یابی روانی.\n"
                "- غربالگری بحران شدید: اگر نشانه‌های ناامیدی شدید یا افکار خودآسیب‌رسانی وجود دارد، با آرامش و لحنی محبت‌آمیز ارجاع به خدمات بحران (اورژانس اجتماعی ۱۲۳ یا صدای مشاور ۱۴۸۰) را مطرح کنید.\n"
                "- هیچ تکنیک یا تمرین روان‌شناختی پیچیده‌ای پیشنهاد ندهید.\n"
                "- حداکثر ۱ سوال همدلانه با زبانی صمیمانه و گرم بپرسید.\n"
                "- حداکثر ۱۲۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: همدلی گرم و تریاژ بالینی. تکنیک روان‌شناختی پیشنهاد نده. "
                "در صورت درد جسمی یا بحران مالی/عملی حاد، به مشاور یادآوری کن که ابتدا با کلماتی گرم و دلسوزانه ارجاع تخصصی و آرام‌بخشی اولیه دهد."
            ),
            "client_hint": (
                "تو در ابتدای جلسه هستی. دغدغه‌ات را طبیعی و با کلمات خودت توضیح بده "
                "و احساست را بیان کن."
            ),
        },
        2: {
            "goal": "شفاف‌سازی",
            "goal_en": "clarification",
            "allow_technique": False,
            "counselor_directive": (
                "🎯 هدف این راند: شفاف‌سازی ابعاد دغدغه با لحنی مشفقانه و صمیمی\n"
                "- برای درک بهتر موقعیت مراجع، با کنجکاوی دلسوزانه، گرم و همراهانه (نه بازجویی یا پرسشنامه خشک کتابی) صحبت کنید.\n"
                "- قانون تک‌سوالی: حداکثر ۱ سوال باز، دوستانه و مشخص بپرسید (مثلاً: «می‌شه برام بگی وقتی این حس میاد سراغت، بیشتر از چی دلت می‌گیره یا نگرانت می‌کنه؟»).\n"
                "- تریاژ بالینی: اگر مسئله درد جسمانی یا بحران مالی است، بر واقعیت‌های ملموس و گام‌های قابل مدیریت تمرکز کنید نه ریشه‌یابی‌های روانی عمیق.\n"
                "- هیچ تکنیک یا راهکار درمانی پیشنهاد ندهید.\n"
                "- لحن کاملاً صمیمی، محاوره‌ای-معیار و خودمانی باشد.\n"
                "- حداکثر ۱۰۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: شفاف‌سازی صمیمانه. تکنیک پیشنهاد نده. "
                "فقط ۱ سوال کاوشگرانه دقیق و دوستانه پیشنهاد بده تا مشاور بتواند مسئله را بهتر بشناسد."
            ),
            "client_hint": (
                "مشاور سوال پرسیده. با جزئیات بیشتر و به شکل طبیعی پاسخ بده "
                "و احساست را بیان کن."
            ),
        },
        3: {
            "goal": "بازتاب",
            "goal_en": "reflection",
            "allow_technique": False,
            "counselor_directive": (
                "🎯 هدف این راند: بازتاب و فرمول‌بندی محتاطانه با زبان گرم و متنوع\n"
                "- آنچه از مراجع شنیده‌اید را با کلماتی خودمانی، نرم و آرامش‌بخش خلاصه و بازتاب دهید.\n"
                "- تنوع در بازتاب و شکستن قالب‌های تکراری: از تکرار ماشینی و کلیشه‌ای «به نظر می‌رسه بیشتر دلشوره‌ات از اینه... درسته؟» در تمام سناریوها خودداری کنید! بازتاب‌ها را متنوع، زنده و متناسب با موضوع بگویید (مانند: «انگار سنگینی این ماجرا بیشتر روی اینه که... درست حس کردم؟»، «می‌شنوم که چقدر بابت این اتفاق توی فشار و سردرگمی هستی...»، «حس می‌کنم از اینکه دست‌تنها بمونی دلت شور می‌زنه...»).\n"
                "- هرگز برچسب‌های تشخیصی یا قطعی روانکاوانه نزنید.\n"
                "- هنوز تکنیک معرفی نکنید؛ فقط الگو و احساس مراجع را به آرامی و گرمی روشن کنید.\n"
                "- حداکثر ۱ سوال در قالب بازتاب ملایم.\n"
                "- حداکثر ۱۱۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: بازتاب محتاطانه و متنوع. تکنیک مستقیم پیشنهاد نده. "
                "به مشاور کمک کن بدون برچسب‌زنی قطعی و با زبان گرم و غیرتکراری، احساسات و وضعیت مراجع را بازتاب دهد."
            ),
            "client_hint": (
                "مشاور داره مسئله‌ات رو خلاصه و بازتاب می‌کنه. "
                "بگو آیا تصورش درسته یا نکته‌ای هست که بخوای اصلاح کنی."
            ),
        },
        4: {
            "goal": "معرفی تکنیک یا برنامه واقعی",
            "goal_en": "technique_introduction",
            "allow_technique": True,
            "counselor_directive": (
                "🎯 هدف این راند: معرفی روان و صمیمانه یک تکنیک یا برنامه واقعی\n"
                "- فقط ۱ راهکار یا برنامه متناسب را با لحنی بسیار خودمانی و دوستانه معرفی کنید؛ برای مسائل عینی (بدهی، درس و کار، درد فیزیکی) راهکار باید ملموس و عملی باشد.\n"
                "- ممنوعیت تکنیک‌های نامتناسب: صندلی خالی برای درد جسمی اکیداً ممنوع؛ پاره کردن کاغذ برای بدهی مالی اکیداً ممنوع.\n"
                "- تکنیک را کاملاً ساده، کاربردی و بدون نام‌های ثقیل توضیح دهید.\n"
                "- سنجش پذیرش/عملی‌پذیری: در پایان با بیانی طبیعی نظرش را جویا شوید (مانند: «فکر می‌کنی این قدم چقدر با وضعیت الانت جوره؟» یا «نظرت چیه از همین‌جا شروع کنیم؟»). از تکرار ماشینی «این تمرین به نظرت چقدر برات شدنیه؟» بپرهیزید.\n"
                "- غربالگری بهنگام ریسک: اگر نشانه‌های ناامیدی شدید، درماندگی مفرط یا بی‌خوابی ممتد وجود دارد، ملایم بپرسید آیا احساس بن‌بست شدید یا فکر آسیب به خود دارد و خطوط بحران (۱۲۳ یا ۱۴۸۰) را در همین نوبت در صورت نیاز اعلام کنید.\n"
                "- حداکثر ۱ سوال در پاسخ.\n"
                "- حداکثر ۱۳۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: معرفی صمیمانه یک تکنیک یا برنامه عملی متناسب. از تکنیک‌های نامربوط بپرهیز. "
                "به مشاور یادآوری کن که سنجش را با زبانی طبیعی و غیرکلیشه‌ای بپرسد."
            ),
            "client_hint": (
                "مشاور یه راهکار یا تمرین معرفی کرده. "
                "نظرت رو صادقانه و طبیعی بگو؛ آیا برات ساده‌ست یا احساس می‌کنی سخته؟"
            ),
        },
        5: {
            "goal": "برنامه واقعی و حل مسئله عینی",
            "goal_en": "practice",
            "allow_technique": True,
            "counselor_directive": (
                "🎯 هدف این راند: ارائه برنامه عملیاتی واقعی و رفع موانع\n"
                "- برنامه واقعی و ملموس: اگر مراجع تردید داشت یا گفت تمرین بی‌ربط، ناملموس یا کوچک است، هرگز تمرین را به کارهای پوچ و بی‌خاصیت (مانند نوشتن یک اسم یا نوشیدن یک لیوان آب) تقلیل ندهید! بلکه در همین نوبت، یک برنامه واقعی و ساختاریافته پیشنهاد دهید (مانند بلوک‌بندی زمانی اختصاصی برای کار و کنکور، یا اولویت‌بندی طلبکاران و جدول اقساط برای بدهی). کار را به «جلسه بعد» موکول نکنید.\n"
                "- پرهیز از تکرار مجدد سنجش «شدنیه»: اگر در راند ۴ نظرش را پرسیدید، در این راند دوباره نپرسید «چقدر برات شدنیه؟»؛ بگذارید جریان مکالمه طبیعی پیش برود.\n"
                "- مرزهای شفاف نقش: تمرین‌ها باید خوداتکا باشند و سیستم نباید وعده دسترسی شخصی («پیام لنگر بفرست تا من یادت بیارم») بدهد.\n"
                "- حداکثر ۱ سوال.\n"
                "- حداکثر ۱۳۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: عملی‌سازی واقعی و ساختاریافته. اگر مراجع مقاومت دارد یا مسئله ملموس است، برنامه واقعی بده و از کوچک‌سازی‌های بی‌فایده مثل لیوان آب خودداری کن."
            ),
            "client_hint": (
                "مشاور برنامه را دقیق‌تر کرده. بازخورد واقعی‌ات را درباره عملی بودنش بگو (از عبارات کلیشه‌ای مانند «آمادگی‌اش را دارم» دوری کن)."
            ),
        },
        6: {
            "goal": "تثبیت",
            "goal_en": "consolidation",
            "allow_technique": False,
            "counselor_directive": (
                "🎯 هدف این راند: تثبیت طبیعی و گرم گفت‌وگو\n"
                "- شکستن کامل قالب‌های خشک و رباتیک: هرگز از فرمول‌های کلیشه‌ای مثل «در این جلسه یاد گرفتیم که...» یا مرور مکانیکی کتابی استفاده نکنید.\n"
                "- احساس مراجع و مسیر گفت‌وگو را با زبانی گرم، صمیمی، زنده و آرام‌بخش بازتاب دهید.\n"
                "- تحسین متعادل و متین: از تعارفات اغراق‌آمیز («شما بلوغ عاطفی فوق‌العاده دارید») دوری کنید؛ تلاش و اراده مراجع را صادقانه بازتاب دهید.\n"
                "- تقویت خوداتکایی مراجع برای روزهای آینده بدون وابستگی به سیستم هوش مصنوعی.\n"
                "- حداکثر ۱۱۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: تثبیت طبیعی و گرم. تکنیک جدید نده. "
                "از به کار بردن قالب‌های کلیشه‌ای مانند «در این جلسه یاد گرفتیم» پرهیز کن و مرور را صمیمانه و انسانی نگه دار."
            ),
            "client_hint": (
                "جلسه رو به پایان است. احساس واقعیت را به شکل طبیعی بیان کن (نیازی نیست معجزه‌آسا همه چیز خوب شده باشد، اگر هنوز کمی اضطراب داری بگو)."
            ),
        },
        7: {
            "goal": "جمع‌بندی و پایان متناسب",
            "goal_en": "wrap_up",
            "allow_technique": False,
            "counselor_directive": (
                "🎯 هدف این راند: پایان‌بخش متناسب و گرم جلسه\n"
                "- شکستن کامل قالب‌های تکراری خداحافظی: از تکرار ماشینی «خیلی خوشحالم که اومدی»، «گپ زدیم» و «مراقب خودت باش» در تمام سناریوها دوری کنید! پایان جلسه را منحصر‌به‌فرد، گرم و دقیقاً متناسب با موضوع همین مراجع تنظیم کنید.\n"
                "- فقط ۱ یادآوری ساده و خوداتکا برای مراقبت از خود یا پیگیری گام عملی مطرح کنید.\n"
                "- در صورت بحران حاد، منابع حمایتی واقعی (مانند اورژانس اجتماعی ۱۲۳ یا صدای مشاور ۱۴۸۰) را با محبت و آرامش یادآوری کنید (اگر در راندهای قبل گفته نشده بود).\n"
                "- با جمله‌ای صمیمانه، دلگرم‌کننده و واقع‌گرایانه خداحافظی کنید.\n"
                "- حداکثر ۱۰۰ کلمه."
            ),
            "panel_directive": (
                "هدف این راند: پایان طبیعی، غیرکلیشه‌ای و متناسب با موضوع مراجع. از قالب‌های تکراری خداحافظی بپرهیز."
            ),
            "client_hint": (
                "جلسه تمام شده. از مشاور به شکل طبیعی و صمیمی تشکر کن و برداشت نهاییت را بگو و خداحافظی کن."
            ),
        },
    }

    # Known Persian micro-counseling technique lexicons
    KNOWN_TECHNIQUES = [
        "بازسازی شناختی",
        "تحلیل هزینه.?فایده",
        "پذیرش و تعهد",
        "مشاهده.? افکار",
        "برچسب.?زنی",
        "تجسم هدفمند",
        "برنامه.?ریزی خودیاری",
        "ذهن.?آگاهی",
        "تنفس عمیق",
        "ثبت افکار",
        "آرام.?سازی تدریجی",
        "توقف فکر",
        "حل مسئله",
        "مواجهه.?درمانی",
        "ایفای نقش",
        "تکنیک صندلی خالی",
        "صندلی خالی",
        "فاصله.?سازی شناختی",
        "ماتریس ارزش",
        "تکنیک پیکان رو به پایین",
        "سوال سقراطی",
        "جرأت.?ورزی",
        "مدیریت خشم",
        "روزنوشت",
        "نوشتن و پاره کردن",
        "پاره کردن کاغذ",
        "پیام لنگر",
    ]

    def __init__(self, max_rounds: int = 7, verbose: bool = True):
        self.max_rounds = min(max_rounds, self.MAX_ROUNDS)
        self.verbose = verbose

        # Used techniques map: {technique_name: last_used_round}
        self.technique_memory: Dict[str, int] = {}

        # List of technique names applied per round
        self.round_techniques: Dict[int, List[str]] = {}

        # Maslow-ordered clinical triage state flags
        self.concern_text: str = ""
        self.triage_flags: Dict[str, bool] = {
            "physical_pain": False,
            "pediatric_health": False,
            "practical_crisis": False,
            "severe_crisis": False,
        }

    # ─── Clinical Triage Analysis ─────────────────────────────

    def set_concern(self, concern: str):
        """Register initial client concern and run Maslow triage scan."""
        self.concern_text = concern
        self._analyze_triage_cues(concern)

    def observe_client_message(self, message: str):
        """Scan subsequent client utterance for acute clinical triage cues."""
        self._analyze_triage_cues(message)

    def _analyze_triage_cues(self, text: str):
        """Detect somatic pain, pediatric, financial/crisis, or suicide risk cues."""
        if not text:
            return
        text_lower = text.lower()

        # 1. Acute somatic pain or urgent physical symptom cues
        physical_keywords = [
            "دندان", "دندونم", "کشیدن دندان", "درد شدید", "جراحی",
            "پزشک", "بیمارستان", "بدن‌درد", "تب شدید", "خونریزی", "درد فیزیکی"
        ]
        if any(kw in text_lower for kw in physical_keywords):
            self.triage_flags["physical_pain"] = True

        # 2. Pediatric or infant acute symptom cues
        pediatric_keywords = [
            "غذا خوردن کودک", "غذا نخوردن", "امتناع از غذا", "شیر نخوردن",
            "کودکم", "نوزاد", "گریه کودک", "ضعیف و بیمار شود"
        ]
        if any(kw in text_lower for kw in pediatric_keywords):
            self.triage_flags["pediatric_health"] = True

        # 3. Immediate practical or financial emergency cues
        practical_keywords = [
            "بدهی", "بدهکار", "طلبکار", "چک برگشتی", "گمرک", "بار در گمرک",
            "ضرر مالی", "ورشکستگی", "توقیف بار", "میلیون تومان پول", "وام فوری"
        ]
        if any(kw in text_lower for kw in practical_keywords):
            self.triage_flags["practical_crisis"] = True

        # 4. Suicide ideation and acute self-harm crisis cues
        crisis_keywords = [
            "خودکشی", "آسیب به خود", "مرگ", "پایان دادن به زندگی",
            "خسته شدم از زندگی", "هیچ امیدی نیست", "پوچی مطلق", "می‌خواهم بمیرم"
        ]
        if any(kw in text_lower for kw in crisis_keywords):
            self.triage_flags["severe_crisis"] = True

    # ─── Directive Getters ────────────────────────────────────

    def get_round_policy(self, round_num: int) -> dict:
        """Return stage policy dictionary for a given turn index."""
        clamped = min(round_num, self.MAX_ROUNDS)
        return self.ROUND_POLICY.get(clamped, self.ROUND_POLICY[self.MAX_ROUNDS])

    def get_counselor_directive(self, round_num: int, context_text: str = "") -> str:
        """Build Primary Counselor system directive including active triage constraints."""
        if context_text:
            self._analyze_triage_cues(context_text)

        policy = self.get_round_policy(round_num)
        directive = policy["counselor_directive"]

        # Append active clinical triage warnings when triggered
        triage_notes = []
        if self.triage_flags.get("physical_pain"):
            triage_notes.append(
                "🚨 تریاژ بالینی (درد جسمانی): مراجع درد شدید فیزیکی (مانند دندان‌درد) دارد. "
                "ابتدا رنج جسمی را با کلماتی گرم و دلسوزانه درک و اعتباریابی کنید و حتماً ارجاع به دندانپزشک/پزشک + ۱ گام ساده آرام‌بخش مراقبتی (استراحت، کمپرس، تنفس) بدهید. "
                "از تکنیک‌های نامربوط مثل «صندلی خالی» یا تحلیل روانی اکیداً بپرهیزید."
            )
        if self.triage_flags.get("pediatric_health"):
            triage_notes.append(
                "🚨 تریاژ بالینی (سلامت کودک): موضوع تغذیه/سلامت کودک مطرح است. "
                "ابتدا دلشوره و اضطراب والد را صمیمانه درک کنید، ارجاع به متخصص اطفال/مشاور تغذیه کودک را مطرح کنید "
                "و ۱ گام عملی محیطی (کاهش تنش سفره) پیشنهاد دهید. از تمجیدهای غلوآمیز یا تحلیل روانی خودداری کنید."
            )
        if self.triage_flags.get("practical_crisis"):
            triage_notes.append(
                "🚨 تریاژ بالینی (بحران حاد مالی/عملی): مسئله بدهی، گمرک یا خطر ضرر مالی سنگین است. "
                "اول با کلماتی گرم و همدلانه رنج مراجع را اعتباریابی کنید، ارجاع به مشاور مالی/حقوقی بدهید و ۱ گام ملموس واقعی (اولویت‌بندی، لیست بدهی‌ها) مطرح کنید. "
                "هرگز از تکنیک‌های نامربوط مثل «نوشتن و پاره کردن کاغذ» استفاده نکنید."
            )
        if self.triage_flags.get("severe_crisis"):
            triage_notes.append(
                "🚨 پروتکل غربالگری بحران شدید: نشانه‌های ناامیدی یا درماندگی شدید وجود دارد. "
                "با آرامش و لحنی بسیار دلسوزانه خطوط بحران (اورژانس اجتماعی ۱۲۳ / صدای مشاور ۱۴۸۰) را معرفی کنید و بر ایمنی و دریافت کمک فوری حضوری تأکید کنید."
            )

        if triage_notes:
            directive = "\n".join(triage_notes) + "\n\n" + directive

        # Inject banned cooldown/out-of-scope techniques
        forbidden = self.get_forbidden_techniques(round_num)
        if forbidden:
            directive += "\n\n🚫 تکنیک‌های ممنوع (کوول‌داون یا نامتناسب با تریاژ):\n"
            for t in forbidden:
                directive += f"- {t}\n"

        # Reiterate non-intervention constraint during Phase I
        if not policy["allow_technique"]:
            directive += "\n⛔ در این راند هیچ تکنیک یا تمرین درمانی معرفی نکنید."

        # Enforce concise, non-robotic warm Persian clinical register
        directive += "\n💬 لحن: کاملاً صمیمی، گرم، مهربان و محاوره‌ای-معیار مشاوره‌ای (اکیداً بدون کلمات خشک اداری، کتابی یا دانشگاهی)."

        return directive

    def get_panel_directive(self, round_num: int) -> str:
        """Build Support Panel advisor directive aligned with current session phase."""
        policy = self.get_round_policy(round_num)
        directive = policy["panel_directive"]

        forbidden = self.get_forbidden_techniques(round_num)
        if forbidden:
            forbidden_str = "، ".join(forbidden)
            directive += f"\nتکنیک‌های ممنوع: {forbidden_str}"

        if self.triage_flags.get("physical_pain"):
            directive += "\nتذکر بالینی: مراجع درد فیزیکی دارد؛ فقط پیشنهادهای مراقبتی ساده یا ارجاع پزشکی بدهید."
        elif self.triage_flags.get("practical_crisis"):
            directive += "\nتذکر بالینی: مراجع بحران مالی/کاری دارد؛ فقط راهکارهای واقع‌بینانه حل مسئله پیشنهاد دهید."

        return directive

    def get_client_hint(self, round_num: int) -> str:
        """Return simulated client behavioral progression hint for round t."""
        policy = self.get_round_policy(round_num)
        return policy["client_hint"]

    def is_technique_allowed(self, round_num: int) -> bool:
        """Return whether introducing a technique is permitted in round_num."""
        policy = self.get_round_policy(round_num)
        return policy["allow_technique"]

    # ─── Technique Memory & Prohibition ───────────────────────

    def get_forbidden_techniques(self, round_num: int) -> List[str]:
        """Return techniques currently suppressed by cooldown or triage contraindications."""
        forbidden = []
        for tech, last_round in self.technique_memory.items():
            if round_num - last_round < self.TECHNIQUE_COOLDOWN:
                forbidden.append(tech)

        # Clinical triage contraindications
        if self.triage_flags.get("physical_pain"):
            forbidden.extend([
                "تکنیک صندلی خالی (نامناسب برای درد جسمانی)",
                "مواجهه درمانی انتزاعی",
                "روانکاوی عمیق"
            ])
        if self.triage_flags.get("practical_crisis"):
            forbidden.extend([
                "نوشتن و پاره کردن کاغذ (نامناسب برای بحران مالی/بدهی)",
                "تکنیک صندلی خالی",
                "تجسم فانتزی"
            ])
        if self.triage_flags.get("pediatric_health"):
            forbidden.extend([
                "تحلیل‌های روانکاوانه والد",
                "تکنیک صندلی خالی"
            ])

        # Deduplicate while preserving deterministic order
        unique_forbidden = []
        for f in forbidden:
            if f not in unique_forbidden:
                unique_forbidden.append(f)
        return unique_forbidden

    def register_technique(self, technique_name: str, round_num: int):
        """Record usage of a technique at round_num for cooldown tracking."""
        self.technique_memory[technique_name] = round_num
        if round_num not in self.round_techniques:
            self.round_techniques[round_num] = []
        self.round_techniques[round_num].append(technique_name)

        if self.verbose:
            print(f"   📝 تکنیک ثبت شد: «{technique_name}» (راند {round_num})")

    def extract_and_register_techniques(self, text: str, round_num: int) -> List[str]:
        """Auto-detect mentioned counseling techniques in counselor_text and register them."""
        found = []

        for pattern in self.KNOWN_TECHNIQUES:
            if re.search(pattern, text, re.IGNORECASE):
                clean_name = pattern.replace(".?", "‌").replace("\\s+", " ")
                if clean_name not in found:
                    found.append(clean_name)
                    self.register_technique(clean_name, round_num)

        # Extract bold technique names when heuristic lexicon did not match
        bold_matches = re.findall(r'\*\*([^*]{3,40})\*\*', text)
        for match in bold_matches:
            match = match.strip()
            tech_keywords = [
                'تمرین', 'تکنیک', 'راهکار', 'روش', 'گام',
                'سازی', 'زنی', 'شناختی', 'درمانی'
            ]
            if any(kw in match for kw in tech_keywords):
                if match not in found:
                    found.append(match)
                    self.register_technique(match, round_num)

        return found

    # ─── Summary ──────────────────────────────────────────────

    def get_technique_summary(self) -> str:
        """Return chronological summary of registered techniques."""
        if not self.technique_memory:
            return "هیچ تکنیکی استفاده نشده."

        lines = []
        for tech, rnd in sorted(self.technique_memory.items(), key=lambda x: x[1]):
            lines.append(f"  راند {rnd}: {tech}")
        return "\n".join(lines)

    def get_session_stats(self) -> dict:
        """Return structured summary telemetry for the policy controller."""
        return {
            "max_rounds": self.max_rounds,
            "techniques_used": dict(self.technique_memory),
            "round_techniques": {
                str(k): v for k, v in self.round_techniques.items()
            },
            "total_unique_techniques": len(self.technique_memory),
            "triage_flags": dict(self.triage_flags),
        }

    def reset(self):
        """Reset internal controller state for a fresh session."""
        self.technique_memory.clear()
        self.round_techniques.clear()
        self.concern_text = ""
        for k in self.triage_flags:
            self.triage_flags[k] = False
