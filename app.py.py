"""
Pakistan Food Composition Table (Revised 2001) - RAG Chatbot
=============================================================
Retrieval-Augmented Generation over the "Food Composition Table for Pakistan
(Revised 2001)" (NWFP Agricultural University Peshawar / UNICEF / Ministry of
Planning & Development).

Stack (all free): Python + FAISS (vector search) + BM25 (keyword search)
+ fastembed (BAAI/bge-small-en-v1.5, ONNX, CPU) + Groq LLM + Gradio UI.
Runs on Google Colab and on Render's free web-service plan.

Why the data is built into this file
------------------------------------
The supplied PDF is a SCANNED book (73 image-only pages, no text layer).
OCR at runtime is not possible on Render's free plan (no Tesseract binary,
512 MB RAM, 0.1 CPU), and raw OCR of these dense tables drops decimal points
(1.1 -> 11). So the 198-food x 22-nutrient table, the 17 traditional dishes,
the weaning / supplementary mixes, the RDA tables and the narrative sections
were transcribed from the PDF page images and verified, and are embedded
below. If a PDF WITH a text layer is placed next to app.py, its pages are
indexed too (see PDF_PATH).

On every startup the app builds the knowledge chunks, creates the embeddings
and loads them into an in-memory FAISS index (in a background thread, so the
web port opens immediately - important on Render).

Environment variables
---------------------
GROQ_API_KEY   (required)  free key from https://console.groq.com/keys
GROQ_MODEL     (optional)  default "openai/gpt-oss-120b"
GROQ_FALLBACK  (optional)  default "openai/gpt-oss-20b" (used on rate limits/errors)
EMBED_MODEL    (optional)  default "BAAI/bge-small-en-v1.5"
PDF_PATH       (optional)  path to a text-based PDF to index in addition
TOP_K          (optional)  number of retrieved chunks, default 8
PORT           (set by Render) web port, default 7860
SHARE          (optional)  "1" to create a public gradio.live link (auto on Colab)
"""

import os
import re
import sys
import glob
import time
import hashlib
import logging
import threading

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np
import faiss
import gradio as gr
from rank_bm25 import BM25Okapi

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("pk-fct-rag")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK = os.getenv("GROQ_FALLBACK", "openai/gpt-oss-20b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = int(os.getenv("TOP_K", "8"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "6500"))  # keeps requests inside Groq free-tier TPM
CACHE_DIR = os.getenv("FASTEMBED_CACHE", os.path.join(APP_DIR, ".fastembed_cache"))
SOURCE = "Food Composition Table for Pakistan (Revised 2001)"

# ----------------------------------------------------------------------------
# Table schema (column numbers follow the printed table)
# ----------------------------------------------------------------------------
NUTRIENTS = [
    # key, label, unit, printed column no.
    ("energy", "Food energy", "kcal", 4),
    ("moisture", "Moisture", "g", 5),
    ("protein", "Protein", "g", 6),
    ("fat", "Fat (lipid)", "g", 7),
    ("carb", "Carbohydrate", "g", 8),
    ("fibre", "Fibre", "g", 9),
    ("ash", "Ash", "g", 10),
    ("calcium", "Calcium", "mg", 11),
    ("phosphorus", "Phosphorus", "mg", 12),
    ("iron", "Iron", "mg", 13),
    ("zinc", "Zinc", "mg", 14),
    ("iodine", "Iodine", "ppm", 15),
    ("thiamin", "Thiamin (vitamin B1)", "mg", 16),
    ("riboflavin", "Riboflavin (vitamin B2)", "mg", 17),
    ("niacin", "Niacin (vitamin B3)", "mg", 18),
    ("vitc", "Vitamin C", "mg", 19),
    ("betacarotene", "Beta-carotene", "mcg", 20),
    ("vita", "Vitamin A", "RE", 21),
    ("cholesterol", "Cholesterol", "mg", 22),
]
NUT = {k: (label, unit) for k, label, unit, _ in NUTRIENTS}

CATEGORIES = {
    "A": "Cereal and cereal products",
    "B": "Legumes (pulses)",
    "C": "Vegetables",
    "D": "Roots and tubers",
    "E": "Spices and condiments",
    "F": "Fruits",
    "G": "Nuts and dry fruits",
    "H": "Dairy products",
    "I": "Meat and meat products",
    "J": "Fish and seafood",
    "K": "Eggs",
    "L": "Fats and oils",
    "M": "Sugar, sweets and beverages",
}

# ----------------------------------------------------------------------------
# DATA 1: Proximate, mineral and vitamin composition (per 100 g edible portion)
# sr|cat|english|urdu|scientific|energy|moisture|protein|fat|carb|fibre|ash|
# calcium|phosphorus|iron|zinc|iodine|thiamin|riboflavin|niacin|vitc|
# betacarotene|vita|cholesterol        ("-" = not determined)
# Values are as printed in the PDF (including a few apparent misprints, see NOTES).
# ----------------------------------------------------------------------------
FOOD_DATA = """
1|A|Barley whole grain flour|Jou|Hordeum vulgare|339|12.9|9.6|2.5|72.6|5.3|3.2|48|235|4.4|2.0|-|0.35|0.17|5.5|0|10|0|0
2|A|Corn whole grain flour|Makai|Zea mays L.|276|13.1|9.6|3.2|70.0|1.8|1.1|12|223|2.2|1.7|45|0.38|0.11|1.9|0|198|47|0
3|A|Corn flakes|Makai|Zea mays L.|375|3.7|7.4|0.4|78.6|1.5|2.5|13|45|2.0|0.3|-|0.41|0.10|2.1|0|0|140|0
4|A|Corn bread|Makai|Zea mays L.|203|51.5|5.4|2.5|38.8|1.2|0.7|13|157|2.2|0.2|-|0.21|0.11|2.1|0|270|0|0
5|A|Millet pearl whole grain flour|Bajra|Pennisetum typhoides|345|11.6|10.5|4.0|69.0|1.7|2.2|26|274|6.5|1.7|-|0.36|0.15|3.3|0|32|0|0
6|A|Oat whole grain flour|Jei|Avena sativa|354|10.9|12.6|5.9|63.2|9.5|2.9|46|372|4.2|3.9|16|0.35|0.09|1.6|0|0|0|0
7|A|Rye whole grain flour|Rei|Secale cereale|334|12.1|12.1|2.2|71.1|1.9|1.7|36|340|3.0|5.6|-|0.42|0.22|1.6|0|0|0|0
8|A|Rice polished|Chaval|Oryza sativa|360|12.1|6.7|0.9|79.5|0.4|0.5|18|128|1.5|1.2|-|0.13|0.04|2.0|0|0|0|0
9|A|Rice polished boiled|Chaval|Oryza sativa|163|67.6|3.2|0.3|28.8|0.1|0.2|4|68|0.6|1.7|-|0.03|0.01|0.3|0|0|0|0
10|A|Rice polished fried|Chaval|Oryza sativa|268|52.3|4.4|12.4|33.7|0.6|0.9|16|65|0.8|1.5|-|0.02|0.00|0.5|0|0|0|0
11|A|Rice flakes|Chaval|Oryza sativa|346|12.2|6.6|1.2|77.2|0.7|2.0|20|238|20.2|1.2|-|0.21|0.05|4.0|0|0|0|0
12|A|Sorghum whole grain flour|Cheri|Sorghum vulgare|341|11.4|10.2|3.9|72.2|2.0|1.8|31|293|4.5|1.0|-|0.40|0.15|3.5|0|47|0|0
13|A|Sorghum bread|Cheri|Sorghum vulgare|267|29.0|5.3|3.4|56.8|3.4|2.0|38|227|7.5|6.0|-|0.37|0.12|3.1|0|0|0|0
14|A|Vermicelli|Savian|Sorghum vulgare|345|12.6|9.6|0.6|74.6|0.2|0.7|35|106|1.9|2.3|-|0.19|0.05|1.9|0|0|0|0
15|A|Wheat whole grain flour|Atta|Triticum aestivum|357|12.7|10.0|1.2|75.1|1.0|0.9|32|108|4.5|2.9|-|0.30|0.06|1.8|0|0|0|0
16|A|Wheat flour refined|Maida|Triticum aestivum|350|12.7|10.8|1.4|75.8|0.8|0.9|27|261|2.6|2.0|8|0.24|0.08|2.4|0|0|0|0
17|A|Wheat flour granular|Suji|Triticum aestivum|370|9.5|10.2|2.0|77.3|0.5|0.5|20|45|3.2|2.7|8|0.28|0.12|2.6|0|0|0|0
18|A|Wheat bread|Nan|Triticum aestivum|369|10.9|10.3|1.7|75.5|1.0|1.1|34|300|3.3|2.2|-|0.28|0.09|0|0|0|0|0
19|A|Wheat bread|Chapati|Triticum aestivum|259|30.9|8.8|1.2|57.0|0.8|1.6|81|56|5.6|2.0|-|0.00|0.00|0|0|0|0|0
20|A|Wheat bread|Parata|Triticum aestivum|364|27.4|8.6|21.4|39.8|1.9|1.8|43|274|4.6|1.8|-|0.00|0.00|0|0|0|0|0
21|A|Wheat bread|Puri|Triticum aestivum|293|37.2|8.6|9.1|44.3|0.0|0.8|17|70|2.7|1.6|-|0.00|0.00|0|0|0|0|0
22|A|Wheat bread|Double Roti|Triticum aestivum|263|35.4|8.4|1.3|54.8|1.5|1.3|26|186|1.9|1.8|-|0.17|0.06|0.9|0|0|0|0
23|A|Wheat flour|Biscuit|Triticum aestivum|440|9.2|9.1|7.2|73.7|0.5|0.7|22|69|1.3|1.8|6|1.11|0.06|0.5|0|0|0|0
24|B|Broad bean raw|Lobia|Vicia faba|341|11.9|25.8|1.4|53.2|5.8|3.1|111|411|5.7|3.1|-|0.50|0.26|2.5|6|78|8|0
25|B|Broad bean cooked|Lobia|Vicia faba|175|58.5|14.2|1.2|20.9|2.7|2.5|43|170|1.7|2.6|-|0.46|0.28|2.3|2|54|12|0
26|B|Chickpea raw|Channa|Cicer arietinum|360|9.8|20.5|3.8|60.7|3.9|2.9|128|330|5.8|3.4|-|0.44|0.19|1.8|8|0|7|0
27|B|Chickpea cooked|Channa|Cicer arietinum|187|51.9|12.4|3.8|28.8|3.7|1.3|111|194|3.1|2.8|-|0.16|0.19|1.6|0|0|0|0
28|B|Cow pea raw|Rawan|Vigna unguiculata|346|9.5|22.1|1.4|62.2|4.2|3.2|125|433|7.1|3.4|-|0.75|0.18|2.1|0|12|5|0
29|B|Cow pea cooked|Rawan|Vigna unguiculata|116|67.3|9.5|0.9|20.3|1.6|1.1|59|157|2.3|2.8|-|0.53|0.20|2.1|0|12|-|0
30|B|Kidney bean raw|Moth|Phaseolus vulgaris|339|10.4|22.0|1.6|59.6|4.5|3.5|154|439|7.0|2.8|-|0.59|0.17|2.0|4|0|1|0
31|B|Kidney bean cooked|Moth|Phaseolus vulgaris|154|59.2|11.4|1.0|25.7|1.9|1.8|46|169|3.6|2.1|-|0.54|0.16|2.0|5|0|-|0
32|B|Lentil raw|Masur|Lens culinaris|348|10.0|24.8|1.1|59.7|3.6|3.0|128|348|10.9|3.9|-|0.37|0.26|2.2|3|0|6|0
33|B|Lentil cooked|Masur|Lens culinaris|178|68.3|11.2|1.4|16.6|2.0|2.0|69|121|2.2|3.0|-|0.14|0.20|2.4|0|0|-|0
34|B|Mung bean raw|Mung|Vigna radiata|337|6.8|22.5|1.4|63.8|3.5|3.4|133|315|6.1|2.7|-|0.44|0.25|2.0|10|82|11|0
35|B|Mung bean cooked|Mung|Vigna radiata|120|66.5|9.2|0.7|23.4|1.0|1.4|57|176|2.3|2.2|-|0.15|0.19|1.6|2|53|12|0
36|B|Mash bean raw|Mash|Phaseolus radiatus|363|7.5|23.4|1.5|62.2|2.2|3.2|140|227|6.0|2.6|-|0.43|0.22|3.4|10|75|114|0
37|B|Mash bean cooked|Mash|Phaseolus radiatus|158|62.5|10.6|1.0|22.5|1.7|1.7|65|84|3.3|2.0|-|0.38|0.20|3.4|18|70|0|0
38|B|Pigeon pea raw|Arhar|Cajanus cajan|345|9.7|21.0|1.6|64.6|1.3|3.6|130|272|4.6|2.8|-|0.43|0.19|2.0|3|20|3|0
39|B|Pigeon pea cooked|Arhar|Cajanus cajan|135|70.2|8.8|0.8|17.1|1.9|1.2|65|137|2.0|2.2|-|0.41|0.19|1.1|0|0|0|0
40|B|Pea garden raw|Matter|Pisum sativum|336|12.0|23.1|1.2|58.2|4.8|2.2|165|363|5.2|1.2|13|0.56|0.18|2.0|2|70|64|0
41|B|Pea garden cooked|Matter|Pisum sativum|84|73.7|8.8|0.6|15.5|0.5|0.9|74|200|3.5|0.7|-|0.50|0.16|1.8|25|60|0|0
42|B|Soybean seed||Glycine max L.|411|9.5|36.0|18.3|28.9|4.3|4.8|229|545|7.6|4.9|-|1.00|0.30|2.3|0|21|2|0
43|B|Sunflower seed||Helianthus annus|236|6.3|24.1|28.5|33.3|5.4|2.4|77|506|6.1|5.1|-|1.20|0.19|2.9|0|0|5|0
44|C|Bath sponge (sponge gourd)|Tori|Luffa aegyptiaca|18|94.0|1.0|0.2|4.0|0.7|0.4|7|54|0.8|-|-|0.03|0.04|0.3|10|28|100|0
45|C|Bottle gourd|Kaddu|Lagenaria vulgaris|15|94.8|1.1|0.2|3.6|0.7|0.5|12|38|0.8|-|-|0.02|0.02|0.6|9|10|21|0
46|C|Bitter gourd|Karela|Momordica charantia|19|93.0|1.1|0.2|4.4|1.1|0.7|21|41|2.0|-|-|0.06|0.04|0.3|64|108|55|0
47|C|Brinjal (eggplant)|Baingan|Solanum melongena|26|88.7|1.2|0.3|5.8|0.7|0.4|21|39|1.0|0.6|-|0.08|0.05|0.3|6|53|8|0
48|C|Cauliflower|Phool Gobhi|Brassica oleracea botrytis|27|92.7|1.8|0.2|4.8|0.7|0.6|25|43|0.8|0.3|-|0.07|0.07|0.4|48|55|2|0
49|C|Cucumber|Khira|Cucumis sativus|16|95.1|0.8|0.1|3.2|0.5|0.5|18|24|0.5|0.2|-|0.03|0.04|0.3|24|26|7|0
50|C|Cabbage|Band Gobhi|Brassica oleracea capitata|23|92.0|1.5|0.2|4.8|0.9|0.6|52|45|0.5|0.2|-|0.06|0.05|0.3|57|240|13|0
51|C|Kulfa (purslane)|Sag kulfa|Portulaca oleracea|23|92.0|1.7|0.3|3.4|0.7|1.5|109|35|5.0|-|-|0.08|0.14|0.6|32|660|719|0
52|C|Lady finger (okra)|Bhindi|Hibiscus esculentus|35|88.4|2.1|0.2|7.9|1.1|1.0|74|58|1.2|-|4|0.07|0.08|0.8|19|52|70830|0
53|C|Lettuce|Salad|Lactuca sativa|18|94.1|1.3|0.2|3.1|0.6|0.8|49|33|1.5|0.3|-|0.06|0.11|0.4|12|919|190|0
54|C|Mountain ebony|Kutchnar|Bauhinia variegata|56|82.1|2.2|0.5|13.0|1.3|1.1|56|54|5.3|-|-|0.02|0.10|1.4|9|0|437|0
55|C|Mustard leaves|Sag Sarson|Brassica campestris var. sarson|55|86.8|3.7|0.4|7.3|1.1|1.2|172|54|8.9|-|-|0.06|0.15|0.5|40|1620|1056|0
56|C|Moongra (radish pods)|Mongra|Raphanus sativus|25|90.5|2.0|0.2|4.6|0.6|1.0|122|45|4.3|-|-|0.08|0.25|1.1|57|0|0|0
57|C|Mint leaves|Podina|Mentha viridis|38|87.3|3.2|0.6|6.6|1.5|1.8|184|59|9.0|-|-|0.15|0.39|1.1|27|2388|1090|0
58|C|Mushroom|Khumbi|Agaricus campestris|16|91.7|2.8|0.2|3.3|0.8|0.8|9|108|0.7|0.2|-|0.10|0.37|4.6|4|0|26|0
59|C|Pepper sweet (capsicum)|Mirch|Capsicum annuum|25|92.3|1.3|0.3|4.8|1.3|0.6|12|31|0.9|0.1|-|0.07|0.06|1.0|134|660|63|0
60|C|Pepper hot (chilli)|Mirch surukh|Capsicum frutescens|35|89.3|1.8|0.3|9.3|2.1|0.6|13|28|0.6|0.1|-|0.09|0.12|0.7|191|400|42|0
61|C|Pumpkin|Halva Kaddu|Cucurbita maxima|44|86.8|1.2|0.2|10.3|0.9|0.8|27|30|0.6|0.3|-|0.05|0.09|0.6|13|1500|160|0
62|C|Spinach|Palak|Spinacia oleracea|27|92.7|2.1|0.4|4.2|0.6|1.1|76|84|4.3|0.5|7|0.13|0.40|0.6|57|4991|672|0
63|C|Tomato|Tamatar|Lycopersicum esculentum|21|93.5|1.1|0.2|4.1|0.5|0.7|14|27|0.7|0.1|10|0.07|0.04|0.5|23|424|62|0
64|C|Tinda (round gourd)|Tinda|Citrullus fistulosus|23|93.5|1.9|0.1|3.6|0.7|0.6|20|36|1.1|-|-|0.07|0.01|0.4|31|192|0|0
65|D|Beet root|Chakunder|Beta vulgaris|45|81.0|1.6|0.2|9.9|0.8|0.9|31|39|0.7|-|-|0.02|0.04|0.3|7|20|678|0
66|D|Carrots|Gajor|Daucus carota|37|82.5|0.9|0.2|9.2|0.9|0.7|42|24|1.5|0.2|8|0.05|0.05|0.7|10|8836|2813|0
67|D|Colocasia (taro)|Arvi|Colocasia antiquorum|89|69.7|1.9|0.2|21.2|0.8|1.3|29|73|1.1|-|-|0.12|0.03|0.6|3|24|0|0
68|D|Garlic bulb|Lahsen|Allium sativum|121|61.0|3.7|0.3|25.7|0.8|1.2|26|122|1.4|1.2|-|0.21|0.06|0.3|9|0|0|0
69|D|Ginger|Adrak|Zingiber officinale|53|78.1|1.7|0.7|11.3|1.7|1.1|17|59|1.7|0.3|-|0.01|0.03|1.5|3|46|0|0
70|D|Onion|Piaz|Allium cepa|44|83.1|1.4|0.2|9.8|0.7|0.6|29|47|0.7|0.2|82|0.05|0.03|0.3|10|9|0|0
71|D|Potato|Alu|Solanum tuberosum|83|77.1|1.9|0.2|19.3|0.4|0.8|9|47|0.8|0.4|9|0.10|0.04|1.3|15|24|0|0
72|D|Radish|Mooli|Raphanus sativus|23|92.8|1.2|0.1|4.6|0.7|0.8|33|28|1.1|0.3|-|0.03|0.03|0.3|26|4|912|0
73|D|Turnip|Shalgum|Brassica rapa|26|80.4|1.1|0.2|5.9|1.0|0.6|33|30|0.46|0.3|-|0.04|0.05|0.5|25|15|0|0
74|E|Caraway (carom seed)|Ajvain|Carum copticum|377|6.4|19.1|17.5|43.8|11.9|6.5|1147|483|15.5|5.5|-|0.00|0.00|0.0|0|0|36|0
75|E|Cardamom|Lachi|Elettaria cardamomum|326|10.1|12.5|5.1|60.3|9.5|5.4|75|182|19.7|0.15|-|0.87|0.70|1.2|0|0|0|0
76|E|Cinnamon|Dal Chenee|Cinnamomum zeylanicum|259|8.8|6.1|1.9|64.6|26.5|4.2|415|69|15.0|2.0|-|0.10|0.40|2.4|0|0|26|0
77|E|Cumin seed|Zera|Cuminum cyminum|336|12.8|17.6|9.6|34.2|18.7|7.1|970|431|25.3|4.8|-|0.55|0.36|2.6|3|522|127|0
78|E|Liquorice root|Molut|Glycyrrhiza glabra|212|9.2|6.3|1.7|43.6|31.5|7.7|578|264|49.8|-|-|0.00|0.00|0.0|0|0|0|0
79|E|Clove|Loung|Syzygium aromaticum|304|9.1|8.1|8.1|63.4|9.1|6.4|705|132|5.5|1.1|-|0.10|0.18|2.1|0|253|53|0
80|E|Turmeric|Haldi|Curcuma domestica|365|11.0|8.5|6.6|67.6|3.2|5.3|145|268|16.8|4.4|-|16.8|0.05|0.1|3|80|0|0
81|E|Coriander|Dhania|Coriandrum sativum|327|11.6|14.6|13.5|27.8|31.9|4.7|590|380|16.7|4.7|-|0.22|0.35|1.1|0|942|0|0
82|E|Pepper black|Siah Mirch|Piper nigrum|268|6.4|16.1|2.9|56.9|1.0|17.2|280|277|20.8|1.4|-|0.00|0.00|0.0|0|0|19|0
83|F|Apple|Seb|Malus sylvestris|57|84.7|0.4|0.3|13.9|0.8|0.3|11|10|0.6|0.1|8|0.03|0.03|0.2|8|39|5|0
84|F|Apricot|Khubani|Prunus armeniaca|53|85.2|0.8|0.3|12.5|0.8|0.6|23|24|0.9|0.3|-|0.04|0.05|0.7|10|1667|261|0
85|F|Banana ripe|Kela|Musa paradisiaca|96|73.5|1.3|0.4|23.6|0.5|0.8|12|30|0.7|0.2|-|0.03|0.05|0.6|10|98|8|0
86|F|Black berry|Gurguray|Rubus fruticosus|64|83.0|1.1|0.5|13.0|2.5|0.6|20|27|2.8|0.3|-|0.10|0.01|12.5|9|7|16|0
87|F|Dates dried|Khajur|Phoenix dactylifera|293|17.7|2.9|0.5|77.3|3.3|1.8|46|68|3.0|0.2|-|0.04|0.07|1.2|2|0|2|0
88|F|Dates fresh|Khajur|Phoenix dactylifera|131|64.3|1.2|0.4|31.6|2.3|1.0|37|35|0.8|0.3|-|0.07|0.05|0.6|12|0|5|0
89|F|Fig fresh|Angeer|Ficus carica|76|80.1|1.2|0.3|17.3|1.7|0.6|82|32|2.1|0.2|-|0.06|0.05|0.5|2|82|14|0
90|F|Grapes (blue)|Angoor|Vitis vinifera blue|74|82.0|0.5|0.3|16.2|1.0|0.5|23|22|0.9|0.1|-|0.10|0.03|0.2|6|30|7|0
91|F|Grapes (green)|Angoor|Vitis vinifera green|71|83.0|0.5|0.3|15.0|1.0|0.6|20|28|0.7|0.1|-|0.10|0.06|0.2|4|50|7|0
92|F|Guava whole|Amrud|Psidium guajava|73|79.9|1.0|0.4|15.3|5.6|0.6|20|26|0.9|0.2|-|0.05|0.07|1.0|217|160|79|0
93|F|Jaman (java plum)|Jaman|Eugenia jambolana|82|85.0|1.0|0.2|13.3|0.3|0.5|6|19|1.0|-|-|0.00|0.01|0.2|21|0|0|0
94|F|Lemon|Limu|Citrus limon cv. Lisbon|30|89.4|0.7|0.7|8.5|0.7|0.4|36|19|0.4|0.1|-|0.04|0.02|0.1|52|14|3|0
95|F|Lichi (lychee)|Lichi|Nephelium litchi|62|82.8|0.9|0.2|15.3|0.2|0.5|10|29|0.3|0.1|-|0.04|0.05|0.5|40|0|0|0
96|F|Lime|Lime|Citrus aurantifolia cv. Khazi|36|89.4|0.6|0.1|7.3|0.6|0.6|15|15|0.3|0.1|-|0.02|0.02|0.1|30|12|1|0
97|F|Lime sweet|Mitta|Citrus aurantifolia cv. Mitta|29|90.2|0.6|0.6|8.0|0.5|0.4|29|16|0.3|0.1|-|0.04|0.03|0.2|47|9|2|0
98|F|Loquat|Lokat (printed as Khajur)|Eriobotrya japonica|45|87.7|0.5|0.2|10.8|0.5|0.4|23|15|0.9|0.1|-|0.03|0.04|0.2|5|854|153|0
99|F|Mango ripe|Aam|Mangifera indica|64|81.6|0.7|0.3|15.5|0.7|0.5|12|15|0.5|0.1|-|0.06|0.05|0.6|37|1280|389|0
100|F|Melon musk|Sarda|Cucumis melo|29|92.0|0.7|0.2|5.4|0.4|0.6|20|16|0.9|0.1|-|0.04|0.03|0.6|30|1500|322|0
101|F|Melon water (watermelon)|Tarbuz|Citrullus vulgaris|23|93.3|0.4|0.1|5.5|0.2|0.3|6|9|0.2|0.1|-|0.03|0.03|0.2|6|180|37|0
102|F|Mulberry black|Shehtut|Morus nigra|76|80.8|1.4|1.0|15.4|0.9|0.7|52|32|2.7|0.1|-|0.04|0.08|0.7|29|0|3|0
103|F|Mandarin (Kinno)|Kinno|Citrus reticulata cv. Kinno|44|86.7|0.7|0.2|11.6|0.6|0.4|23|20|0.5|0.2|18|0.63|0.05|0.3|25|800|98|0
104|F|Mandarin (Narangi)|Narangi|Citrus reticulata cv. Narangi|46|87.5|0.8|0.2|10.0|0.4|0.3|28|19|0.4|0.3|18|0.06|0.03|0.3|35|1000|92|0
105|F|Orange sweet|Malta|Citrus sinensis cv. Malta|43|87.8|0.8|0.2|10.0|0.8|0.4|18|18|0.5|0.1|18|0.07|0.03|0.4|43|300|21|0
106|F|Peach|Aru|Prunus persica|47|86.9|0.7|0.2|11.4|0.9|0.5|11|24|1.0|0.1|-|0.02|0.04|0.7|9|59|54|0
107|F|Pear|Nashpati|Pyrus communis|58|84.8|0.6|0.2|13.4|1.3|0.3|14|21|0.6|0.1|4|0.03|0.03|0.4|6|55|2|0
108|F|Persimmon|Amlok|Diospyros kaki|68|80.7|0.8|0.3|17.0|1.1|0.5|17|22|0.4|0.1|-|0.04|0.05|0.4|21|2604|217|0
109|F|Pineapple|Ananas|Ananas comosus|45|87.4|0.7|0.2|11.0|0.5|0.4|15|16|0.7|0.1|-|0.06|0.03|0.3|25|18|2|0
110|F|Plum|Alucha|Prunus domestica|51|84.9|0.7|0.3|13.4|0.5|0.3|12|16|0.6|0.1|-|0.03|0.04|0.4|10|126|32|0
111|F|Pomegranate|Anar|Punica granatum|66|81.1|1.0|0.4|16.4|2.3|0.5|15|28|0.8|0.1|-|0.06|0.05|0.4|13|19|0|0
112|F|Papaya ripe|Papita|Carica papaya|43|87.4|0.4|0.3|11.2|0.6|0.3|20|18|0.4|0.1|-|0.03|0.04|0.3|59|666|28|0
113|F|Phalsa|Falsa|Grewia asiatica|78|77.8|1.6|0.5|17.9|1.2|1.1|45|39|3.2|-|-|0.06|0.00|0.3|22|418|0|0
114|F|Strawberry||Fragaria spp.|35|90.2|0.7|0.4|7.8|1.4|0.4|26|32|0.9|0.13|-|0.04|0.04|0.3|46|40|533|0
115|F|Zizyphus (jujube, desi ber)|Desi Ber|Zizyphus jujuba|79|74.8|1.6|0.4|22.4|1.1|0.7|28|31|2.4|0.2|-|0.02|0.04|0.7|66|20|15|0
116|F|Zizyphus (jujube, sova ber)|Sova Ber|Zizyphus jujuba|67|82.2|1.2|0.3|15.3|0.5|0.6|12|11|2.5|0.1|-|0.02|0.04|0.7|76|21|0|0
117|G|Almond|Badam|Prunus amygdalus|613|4.3|18.3|55.0|19.3|2.6|2.8|263|467|4.5|3.4|17|0.25|0.60|4.5|0|0|1|0
118|G|Anise (fennel seed)|Sonf|Foeniculum vulgare|345|2.1|17.4|3.5|59.6|13.6|3.8|1180|330|3.6|5.3|-|0|0|0|0|0|31|0
119|G|Walnut|Akhrot|Juglans regia|654|3.3|17.5|63.4|13.2|1.9|1.9|94|334|2.5|3.1|-|0.45|0.09|2.4|4|0|4|0
120|G|Betel nut|Sipari|Areca catechu|390|11.2|4.8|10.4|65.9|13.3|1.4|293|103|4.2|-|-|0.21|0.40|1.3|0|0|0|0
121|G|Cashew nut|Kaju|Anacardium occidentale|528|4.7|20.3|43.7|28.4|1.3|2.5|37|442|3.3|5.6|-|0.46|0.24|1.9|1|40|0|0
122|G|Coconut|Kopra|Cocos nucifera|321|49.9|3.1|29.2|16.4|3.0|0.9|24|129|2.0|1.1|-|0.07|0.03|0.6|3|0|0|0
123|G|Chilgoza roasted (pine nut)|Chilgoza|Pinus gerardiana|572|4.7|17.3|40.0|35.2|1.0|2.4|100|375|3.1|-|-|0.32|0.30|3.6|0|0|0|0
124|G|Pistachio|Pista|Pistacia vera|590|4.2|22.5|55.7|14.1|1.7|2.6|130|420|6.0|2.2|-|0.70|0.19|1.6|0|26|55|0
125|G|Poppy seed|Khash-khash|Papaver somniferum|452|4.7|14.2|2.0|76.8|1.8|5.7|969|638|5.8|6.2|-|0.88|0.00|0.9|0|0|0|0
126|G|Peanut|Mongphali|Arachis hypogaea (printed as Pyrus communis)|552|4.5|25.0|44.1|23.1|2.5|2.5|70|362|2.6|1.8|-|0.82|0.21|14.8|0|37|0|0
127|G|Sesame seed|Till|Sesamum indicum|580|5.9|19.2|51.6|17.0|3.5|3.1|694|429|16.9|7.8|-|0.77|0.41|5.3|0|60|1|0
128|G|Raisin|Kish Mish|Vitis vinifera|312|16.8|3.1|0.8|77.1|0.7|2.0|41|78|4.1|0.3|-|-|0.08|0.5|1|0|1|0
129|H|Butter milk|Lassi||31|93.9|0.8|1.2|0.6|0|0.2|30|30|0.8|0.4|-|0.04|0|0|0|0|8|4
130|H|Curd|Dahi||52|90.1|2.9|3.1|3.3|0|0.7|130|95|0.3|-|-|0.05|0.16|0.1|0|0|0|0
131|H|Cheese|Paneer||35|42.4|22.4|26.7|4.2|0|4.3|545|300|2.0|3.1|27|0.05|0.40|0.3|0|400|278|105
132|H|Cream|Balai||361|56.4|2.3|38.9|2.2|0|0.6|60|50|0.1|-|7|0.03|0.14|0.1|1|144|252|37
133|H|Milk buffalo fluid whole|||105|82.6|4.5|7.8|4.4|0|0.8|173|103|0.2|0.2|-|0.05|0.12|0.1|1|26|53|19
134|H|Milk cow fluid whole|||66|87.4|3.3|3.9|4.6|0|0.7|120|87|0.3|0.2|11|0.04|0.16|0.2|1|28|44|14
135|H|Milk goat fluid whole|||70|86.6|3.4|3.8|7.1|0|0.7|150|120|0.1|0.4|-|0.04|0.12|0.3|1|0|56|11
136|H|Milk human fluid whole (breast milk)|||62|86.9|1.3|3.9|7.2|0|0.2|32|19|0.2|0.2|-|0.02|0.05|0.2|5|0|64|14
137|H|Milk cow dried skimmed (skimmed milk powder)|||331|3.4|36.4|1.1|52.0|0|6.9|1272|1017|1.4|4.1|7|0.37|1.80|1.0|7|0|8|20
138|H|Milk cow dried whole (whole milk powder)|||466|3.7|25.2|25.1|37.2|0|5.9|938|739|0.6|3.3|-|0.28|1.36|0.9|7|0|280|97
139|H|Yogurt|||71|83.5|3.5|1.2|5.3|0|0.9|166|142|0.4|0.6|-|0.03|0.14|0.1|0|5|30|13
140|H|Ice cream|||148|67.3|3.9|4.5|22.0|0|0.8|122|105|0.1|0.7|-|0.04|0.19|0.1|1|23|117|59
141|I|Beef|Gai ka Ghost|Bos taurus|244|62.9|17.6|18.6|0|0|0.9|12|161|2.4|1.0|-|0.06|0.23|4.4|0|621|0|99
142|I|Beef liver|Kalajee|Bos taurus|136|70.5|19.1|3.4|5.3|0|1.3|6|322|7.4|3.9|150|0.31|1.59|12.1|32|2600|12301|354
143|I|Beef kidney|Gurday|Bos taurus|125|77.2|14.8|5.3|1.5|0|1.2|13|206|6.7|1.9|-|0.32|1.90|6.3|14|0|264|285
144|I|Beef heart|Dil|Bos taurus|112|77.6|15.9|4.4|1.3|0|1.1|6|164|4.3|2.4|-|0.41|0.32|6.7|3|8|0|140
145|I|Buffalo meat|Bains ka Ghost|Bubalus bubalis|123|76.4|19.0|3.2|2.0|0|1.1|12|188|3|1.9|-|0.07|0.35|4.1|0|0|0|46
146|I|Chicken meat|Murghi Ghost|Gallus domesticus|187|68.7|18.8|17.6|0|0|1.1|15|187|1.9|1.5|67|0.08|0.16|7.6|0|42|16|70
147|I|Duck meat|Batak Ghost|Anas boschas domesticus|326|56.3|16.0|27.7|0|0|0.9|14|181|1.6|1.9|-|0.09|0.22|5.5|0|0|24|77
148|I|Goat meat (mutton)|Bakri Ghost|Capra hircus|164|71.5|19.6|11.2|0.1|0|1.3|10|163|2.2|4.5|-|0.16|0.18|4.5|0|0|0|84
149|I|Goat liver|Kalajee|Capra hircus|152|69.7|19.2|8.3|3.4|0|1.4|8|395|5.8|-|-|0.42|3.30|18|47|2850|4091|350
150|I|Goat kidney|Gurday|Capra hircus|104|77.6|18.0|2.8|0.2|0|1.2|18|264|6.4|-|-|0.45|1.60|8|7|0|0|0
151|I|Goat heart|Dil|Capra hircus|126|78.8|11.0|8.3|1.8|0|0.6|10|100|4.2|-|-|1.50|2.01|22.7|8|0|0|0
152|I|Sheep meat (lamb/mutton)|Domba Ghost||175|69.5|17.5|7.7|1.0|0|1.2|7|171|2.2|-|-|0.13|0.19|4.5|0|0|0|98
153|I|Pigeon meat|Kabootar Ghost|Columba domesticus|171|66.8|23.2|8.5|0|0|1.2|12|290|3.4|2.7|-|0.11|0.28|5.3|0|0|28|90
154|I|Crab|Kaikra|Portunus pelagicus|88|77.7|16.7|1.7|1.4|0|2.1|116|168|1.8|3.5|33|0.08|0.03|0.2|0|45|2|78
155|J|Fish (Rohu / Roa)|Muchli|Labeo rohita|101|75.8|19.0|2.2|2.9|0|2|105|90|1.1|1.3|-|0.05|0.07|0.7|0|22|0|60
156|J|Fish (Pomfret)|Muchli||87|77.9|18.9|1.4|1.8|0|1.5|150|225|0.9|1.2|-|0.10|0.15|2.6|0|20|0|0
157|J|Fish (Khaga)|Muchli||104|76.1|19.7|1.8|1.1|0|1.3|40|80|0.2|1.1|-|0.04|0.10|2.2|0|30|0|0
158|J|Fish (Shanghara)|Muchli||132|72.4|21.2|3.4|1.8|0|1|36|75|0.9|1.0|-|0.08|0.12|1.8|0|40|0|0
159|J|Fish (Soal / Sole, snakehead)|Muchli|Ophiocephalus striatus|117|74.5|20.1|2.9|2.2|0|1.5|88|120|0.7|1.3|24|0.12|0.08|2.0|0|20|0|50
160|J|Fish (Surmai / kingfish)|Muchli|Cybium commersonii|103|74.4|21.0|2.2|1.8|0|1.5|92|165|1.8|1.2|-|0.13|0.20|0.8|3|30|26|0
161|J|Lobster|Jhenga|Palaemon spp.|91|78.2|18.5|1.3|0.9|0|1.5|60|214|1.0|3.0|9|0.01|0.80|3.0|2|0|28|95
162|J|Prawn|Jhenga|Penaeus spp.|96|79.5|16.5|1.3|1.1|1.1|1.5|120|217|1.0|1.3|-|0.03|0.80|3.0|0|0|11|0
163|J|Shrimp|Jhenga|Palaemonidae|102|78.1|17.0|1.0|0|0|1.5|257|267|1.6|1.2|-|0.85|0.12|2.2|1|0|18|147
164|K|Chicken egg white (raw)|||50|87.8|10.5|0.1|1.4|0|0.6|9|11|0.4|0.01|-|0.01|0.30|0.1|0|0|0|0
165|K|Chicken egg yolk (raw)|||350|51.4|16.1|31.0|0.5|0|1.8|150|538|6.5|3.1|-|0.23|0.42|0.1|0|626|584|1281
166|K|Chicken egg whole (raw)|||155|72.2|12.2|11.2|0.8|0|1.0|54|210|2.7|1.1|-|0.10|0.29|0.1|0|224|191|425
167|K|Chicken egg boiled|||163|74.3|12.8|11.7|0.8|0|0.0|63|227|3.2|1.1|-|0.10|0.37|0.1|0|0|168|424
168|K|Duck egg white (raw)|||53|87.1|10.5|0.1|1.6|0|0.7|5|7|0.0|1.4|-|0.00|0.00|0.2|0|0|0|0
169|K|Duck egg yolk (raw)|||365|47.9|13.4|32.1|4.8|0|1.8|145|326|5.0|3.2|-|0.51|0.91|0.2|0|695|1992|0
170|K|Duck egg whole (raw)|||183|68.0|12.8|13.5|4.3|0|1.2|56|204|2.9|1.4|-|0.15|0.35|0.2|0|198|420|884
171|K|Duck egg boiled|||193|71.3|13.2|14.2|0.7|0|0.0|63|220|3.6|1.2|-|0.13|0.34|0.2|0|0|467|0
172|L|Butter|||721|16.5|0.8|80.6|1.1|0|0.5|25|22|0.2|0.1|26|0.01|0.12|0.1|0|480|754|219
173|L|Ghee|||874|0.5|0.3|99.1|0.0|0|0.1|2|3|0.0|-|-|0.00|0.00|0.0|0|450|576|0
174|L|Ghee (buffalo)|||900|0.2|0.2|99.5|0.0|0|0.1|0|0|0.0|-|-|0.00|0.00|0.0|0|570|590|80
175|L|Lard (raw)|||899|0.0|0.2|99.9|0.0|0|0|0|0|0.0|0.1|-|0.00|0.00|0.0|0|0|0|95
176|L|Dalda (hydrogenated oil / vanaspati ghee)|||892|0.0|0.0|100.0|0.0|0|0|0|0|0.0|-|-|0.00|0.00|0.0|0|0|0|0
177|L|Corn oil|||900|0.0|0.0|100.0|0.0|0|0|0|0|0.0|0.0|-|0.00|0.00|0.0|0|0|0|0
178|L|Soybean oil|||887|0.1|0.0|99.9|0.0|0|0|0|0|0|0.02|-|0|0|0.0|0|0|0|0
179|L|Sunflower oil|||900|0.0|0.0|100.0|0.0|0|0|0|0|0|-|-|0|0|0.0|0|0|0|0
180|L|Coconut oil|||884|0.0|0.0|99.9|0.0|0|0|2|3|0|0|-|0|0|0.0|0|0|0|0
181|L|Cotton (cottonseed) oil|||882|0.0|0.0|100.0|0.0|0|0|0|0|0|0|-|0|0|0.0|0|0|0|0
182|L|Olive oil|||900|0.0|0.0|99.9|0.0|0|0|0|0|0|0.1|-|0|0|0.0|0|0|0|0
183|L|Groundnut (peanut) oil|||882|0.0|0.0|100.0|0.0|0|0|0|0|0|0|-|0|0|0.0|0|0|0|0
184|L|Sesame oil|||886|0.1|0.2|99.9|0.1|0|0|10|5|0.1|0|-|0.01|0.07|0.1|0|0|0|0
185|M|Sugar white|||390|0.4|0.0|0.0|99.5|0.0|0.1|6|1|0.6|0.0|2|0|0|0|0|0|0|0
186|M|Sugar brown|||371|2.7|0.0|0.0|95.8|0.0|1.5|80|30|2.8|2.9|2|0.01|0.03|0.2|0|0|0|0
187|M|Gur (jaggery)|||310|5.9|0.2|0.0|90.1|0.0|3.6|45|40|3.1|0.0|2|0|0|0|3|0|0|0
188|M|Honey|||310|14.8|0.3|0.2|81.5|0.1|0.2|6|11|0.9|0.4|-|0.01|0.04|0.2|0|0|0|0
189|M|Barfi|||384|3.4|1.5|0.8|92.2|2.5|0.9|76|15|1.7|0.2|-|0|0|0|0|0|0|0
190|M|Jaleebe (jalebi)|||395|10.8|0.8|9.8|77.6|1.2|0.4|70|14|1.6|0.0|-|0|0|0|0|0|0|0
191|M|Koa (khoya, whole buffalo milk)|||401|35.6|14.6|31.2|15.5|0.0|3.1|650|420|5.8|-|-|0|0|0|0|0|0|0
192|M|Halwa Sohen (sohan halwa)|||481|2.4|0.3|19.9|76.3|7.9|0.1|8|7|1.0|-|-|0|0|0|0|0|0|0
193|M|Carbonated beverages (Pepsi, Coke, 7-Up)|||39|90.2|0.0|0.0|9.8|0.0|0.0|0|0|0.0|0.01|3|0|0|0.0|0|0|0|0
194|M|Lemon juice|||43|89.4|0.3|0.0|10.0|0.0|0.3|6|18|0.1|0.1|-|0.02|0|0.1|5|0|2|0
195|M|Mango juice|||74|85.5|0.4|0.4|12.8|0.5|0.4|14|16|1.3|0.2|-|0.08|0.06|0.5|0|0|0|0
196|M|Coffee instant (dry powder)|||134|2.6|0.0|0.0|35.0|0.0|9.7|179|383|5.6|0.4|-|0.00|0.21|30.6|0|0|0|0
197|M|Black tea leaves dried|||292|8.5|22.4|2.4|59.0|8.4|5.0|319|327|24.3|3.2|-|0.06|0.78|7.3|9|2700|0|0
198|M|Green tea leaves dried|||300|7.6|26.3|4.8|52.1|8.9|4.7|243|413|18.9|0.03|-|0.37|1.30|4.9|230|8400|0|0
"""

# Extra search names (common spellings / Roman-Urdu). Search helpers only.
ALIASES = {1: 'jau',
 2: 'maize flour, makki atta, cornmeal',
 4: 'makki ki roti',
 5: 'bajra',
 6: 'oats, jau, oatmeal',
 8: 'white rice, chawal',
 9: 'boiled rice, cooked rice',
 10: 'fried rice',
 14: 'seviyan, sewaiyan',
 15: 'atta, whole wheat flour, roti flour',
 16: 'maida, white flour, all purpose flour',
 17: 'suji, sooji, semolina, rava',
 18: 'naan',
 19: 'roti, phulka, chapatti',
 20: 'paratha, parotha',
 21: 'poori',
 22: 'bread, sliced bread, double roti',
 23: 'biscuits, cookies',
 24: 'fava bean',
 26: 'chana, chickpeas, garbanzo, kabuli chana',
 27: 'boiled chana',
 28: 'lobia, black eyed peas',
 30: 'rajma, red kidney beans',
 32: 'masoor dal, masoor daal, red lentil, lentil, lentils, masoor',
 33: 'masoor dal cooked, cooked lentils, boiled lentil',
 34: 'moong dal, mung daal, green gram',
 35: 'moong dal cooked',
 36: 'urad, mash daal, black gram, maash',
 37: 'mash daal cooked',
 38: 'toor dal, arhar daal',
 40: 'peas, matar, green peas',
 41: 'boiled peas',
 42: 'soya bean, soybean',
 43: 'sunflower seeds',
 44: 'tori, turai, ridge gourd, sponge gourd',
 45: 'lauki, ghia, kaddu, doodhi',
 46: 'karela',
 47: 'baingan, eggplant, aubergine',
 48: 'phool gobi, gobhi',
 49: 'kheera',
 50: 'band gobi, patta gobhi',
 52: 'bhindi, okra, bhindi tori',
 53: 'salad patta',
 54: 'kachnar',
 55: 'sarson ka saag, saag',
 56: 'mongray',
 57: 'podina, pudina, mint',
 58: 'khumb, khumbi',
 59: 'shimla mirch, capsicum, bell pepper',
 60: 'hari mirch, green chilli, red chilli',
 61: 'kaddu, halwa kaddu',
 62: 'palak',
 63: 'tamatar',
 64: 'tinda, apple gourd',
 65: 'chukandar, beetroot',
 66: 'gajar, carrot',
 67: 'arvi, taro',
 68: 'lehsan, garlic',
 69: 'adrak',
 70: 'pyaz, piyaz, onion',
 71: 'aloo, aalu, potato',
 72: 'mooli, radish',
 73: 'shaljam, shalgam',
 74: 'ajwain, carom seeds',
 75: 'elaichi, ilaichi',
 76: 'dalchini, daarcheeni',
 77: 'zeera, jeera, cumin',
 78: 'mulethi, mulathi',
 79: 'laung, cloves',
 80: 'haldi',
 81: 'dhania, dhaniya, coriander seeds',
 82: 'kali mirch, black pepper',
 83: 'saib, seb',
 84: 'khubani',
 85: 'kela',
 86: 'blackberry',
 87: 'chuhara, khajoor, dried dates',
 88: 'khajoor, fresh dates',
 89: 'anjeer, fig',
 90: 'angoor, kala angoor',
 91: 'angoor, green grapes',
 92: 'amrood, guava',
 93: 'jamun, java plum',
 94: 'nimbu, lemon',
 95: 'litchi, lychee',
 96: 'lime',
 97: 'mitha, sweet lime',
 98: 'lokat, loquat',
 99: 'aam, mango',
 100: 'kharbooza, sarda, muskmelon, cantaloupe',
 101: 'tarbooz, watermelon',
 102: 'shahtoot',
 103: 'kinnow, kinoo',
 104: 'narangi, orange',
 105: 'malta, orange',
 106: 'aaru, peach',
 107: 'nashpati, pear',
 108: 'amlok, japani phal',
 109: 'ananas',
 110: 'aloo bukhara, alucha',
 111: 'anaar',
 112: 'papita',
 113: 'falsa, phalsa',
 114: 'strawberry',
 115: 'ber, desi ber',
 116: 'ber, sova ber',
 117: 'badam, badaam',
 118: 'sonf, saunf, fennel',
 119: 'akhrot',
 120: 'supari, betel nut',
 121: 'kaju',
 122: 'nariyal, khopra, copra',
 123: 'chilgoza, pine nut',
 124: 'pista, pistachio',
 125: 'khashkhash, khas khas, poppy',
 126: 'moongphali, mungphali, groundnut, peanuts',
 127: 'til, sesame',
 128: 'kishmish, raisins, sultana',
 129: 'lassi, chaach',
 130: 'dahi, yoghurt',
 131: 'paneer, cottage cheese',
 132: 'malai, balai',
 133: 'bhains ka doodh, buffalo milk',
 134: 'gaye ka doodh, cow milk, milk',
 135: 'bakri ka doodh, goat milk',
 136: "breast milk, mother's milk, maa ka doodh",
 137: 'skim milk powder, skimmed milk powder',
 138: 'milk powder, whole milk powder',
 139: 'yoghurt, dahi',
 140: 'ice cream, kulfi',
 141: 'beef, gaye ka gosht, bara gosht',
 142: 'kaleji, beef liver',
 143: 'gurday',
 144: 'dil',
 145: 'buffalo meat, bara gosht',
 146: 'chicken, murgh, murghi',
 147: 'duck, batakh',
 148: 'mutton, bakra, chota gosht',
 149: 'kaleji',
 150: 'gurday, kapooray',
 151: 'dil',
 152: 'lamb, mutton, dumba',
 153: 'kabootar',
 154: 'crab, kekra',
 155: 'rohu, rahu, fish',
 156: 'pomfret, paplet',
 157: 'khagga',
 158: 'singhara fish',
 159: 'sole, sol',
 160: 'surmai, kingfish',
 161: 'jhinga, lobster',
 162: 'jhinga, prawns',
 163: 'jhinga, shrimp',
 164: 'egg white, anda safedi',
 165: 'egg yolk, anda zardi',
 166: 'egg, anda, eggs',
 167: 'boiled egg, ubla anda',
 168: 'duck egg white',
 169: 'duck egg yolk',
 170: 'duck egg, batakh ka anda',
 171: 'boiled duck egg',
 172: 'makhan, makkhan',
 173: 'desi ghee',
 174: 'desi ghee, bhains ka ghee',
 175: 'charbi',
 176: 'banaspati, vanaspati, dalda ghee',
 177: 'makai ka tail',
 178: 'soybean oil',
 179: 'surajmukhi ka tail',
 180: 'nariyal ka tail',
 181: 'binola tail, cottonseed oil',
 182: 'zaitoon ka tail',
 183: 'moongphali ka tail, peanut oil',
 184: 'til ka tail',
 185: 'cheeni, chini, white sugar',
 186: 'brown sugar, shakar',
 187: 'gur, jaggery',
 188: 'shahad',
 189: 'barfi, burfi',
 190: 'jalebi',
 191: 'khoya, khoa',
 192: 'sohan halwa',
 193: 'cola, soft drink, pepsi, coke, 7up',
 194: 'nimbu pani',
 195: 'aam ka ras',
 196: 'coffee',
 197: 'chai, chai patti, tea',
 198: 'sabz chai, green tea, qehwa'}

# Remarks about values that look like printing errors in the source.
NOTES = {52: 'Vitamin A is printed as 70830 RE for lady finger (okra); this is far outside the range of other vegetables and '
     'is probably a misprint - treat with caution.',
 80: 'Thiamin is printed as 16.8 mg for turmeric (the same figure as its iron value); this is probably a misprint.',
 98: "The Urdu name is printed as 'Khajur' in the table, which appears to be a misprint for Lokat (loquat).",
 126: "The scientific name is printed as 'Pyrus communis' (pear) in the table; peanut is Arachis hypogaea.",
 131: 'Energy is printed as 35 kcal for cheese (paneer), but its protein (22.4 g) and fat (26.7 g) imply roughly 350 '
      'kcal; the printed 35 is probably a misprint (likely 351).',
 196: 'Proximate values for instant coffee sum to well under 100 g in the printed table.'}

# ----------------------------------------------------------------------------
# DATA 2: 17 traditional dishes (per 100 g edible portion)
# no|dish|energy kcal|moisture g|protein g|fat g|carb g|fibre g|ash g|calcium mg|iron mg|vitamin C mg
# ----------------------------------------------------------------------------
TRAD_DATA = """
1|Chapati|282|31.0|9.7|2.0|54.7|1.0|1.6|0.5|0.2|0.9
2|Daal Masoor Curry (red lentil curry)|96|75.1|5.2|2.5|12.6|1.0|1.2|0.8|1.1|3.0
3|Alu Ghosht (potato meat curry)|120|73.0|7.0|4.0|13.0|2.0|1.0|1.1|0.5|1.4
4|Kalool (kidney bean curry)|162|58.0|11.7|1.5|24.3|2.5|2.0|1.0|0.8|2.1
5|Kofta (meat balls)|152|65.0|13.5|4.0|14.5|0.0|3.0|1.1|1.0|0.3
6|Pulao Gosht (rice with beef)|179|62.0|11.0|6.0|18.9|1.1|1.0|1.0|0.3|0.0
7|Shami Kabab|137|68.0|10.2|3.0|16.3|0.0|2.5|1.0|0.9|0.4
8|Chapal Kabab (chapli kabab)|134|74.0|5.0|6.5|12.8|1.5|1.3|0.3|1.5|0.2
9|Chicken Curry|167|68.0|9.8|8.5|11.7|0.0|1.0|3.0|0.5|0.0
10|Haleem|156|62.4|10.2|2.0|23.2|1.0|1.0|31.0|1.2|8.6
11|Machli (fried fish)|237|58.0|23.7|14.2|1.8|0.3|1.1|42.0|1.5|0.2
12|Sajji (roasted meat)|157|60.5|17.2|6.6|1.5|0.0|1.2|15.0|1.8|0.0
13|Biryani (rice with meat)|197|57.6|9.1|6.7|23.8|0.8|1.2|52.0|0.9|3.6
14|Halwa Suji (semolina halwa)|337|21.0|2.9|12.0|52.1|12.0|0.2|0.7|0.1|0.0
15|Zarda (sweet rice)|246|43.0|4.5|4.0|46.5|0.5|1.5|0.4|0.5|0.3
16|Kheer (rice pudding)|125|72.2|3.6|2.7|18.2|0.2|1.1|137|0.2|1.7
17|Halwa Gajjar (carrot halwa)|410|22.6|5.1|24.2|42.0|2.1|1.8|150|1.1|2.0
"""

# ----------------------------------------------------------------------------
# DATA 3: Narrative sections, reference tables, weaning mixes and recipes
# (each "## " heading becomes one retrievable chunk)
# ----------------------------------------------------------------------------
KB_TEXT = r"""
## About the document: Food Composition Table for Pakistan (Revised 2001)
Title: Food Composition Table for Pakistan (Revised 2001). Prepared by the Department of Agricultural Chemistry, NWFP Agricultural University, Peshawar, with UNICEF Islamabad and the Ministry of Planning and Development, Government of Pakistan. Author: Prof. Dr. Tajammal Hussain. Financial assistance came from UNICEF Islamabad. Analytical work was done at NWFP Agricultural University, Peshawar (lecturers Ms. Farzana Yasmeen and Mr. Javaid Iqbal; graduate students of the Department of Agricultural Chemistry assisted). Overall supervision: Dr. Mushtaq A. Khan (Senior Chief, Health and Nutrition, Planning and Development Division); Dr. Saba Mebrahtu (Nutrition Project Officer, UNICEF) gave suggestions and monitoring; Dr. Thaneoke Kyaw-Myint (Chief, PHEC, UNICEF Islamabad) co-signed the preface.
Contents: Preface; Acknowledgements; Introduction; Sources of Data and Methodology; Proximate composition, mineral and vitamin content of foods in 13 groups (A Cereal and cereal products, B Legumes, C Vegetables, D Roots and tubers, E Spices and condiments, F Fruits, G Nuts and dry fruits, H Dairy products, I Meat and meat products, J Fish, K Eggs, L Fats and oils, M Sugar, sweets and beverages); Weaning and supplementary food mixes; Traditional foods (nutrient composition, ingredients and methods of preparation); Bibliography.
The table covers 198 food items (about 200 commodities) plus 17 traditional dishes and 5 weaning foods and 4 supplementary food mixes. All values are per 100 g of edible portion. Columns: 0 Sr. No.; 1 English name; 2 Urdu name; 3 Scientific name; 4 Food energy (kcal); 5 Moisture (g); 6 Protein (g); 7 Lipid/fat (g); 8 Carbohydrate (g); 9 Fibre (g); 10 Ash (g); 11 Calcium (mg); 12 Phosphorus (mg); 13 Iron (mg); 14 Zinc (mg); 15 Iodine (ppm); 16 Thiamin/vitamin B1 (mg); 17 Riboflavin/vitamin B2 (mg); 18 Niacin (mg); 19 Vitamin C (mg); 20 Beta-carotene (mcg); 21 Vitamin A (retinol equivalents, RE); 22 Cholesterol (mg). A dash (-) in the table means the value was not determined / not reported.

## Preface: nutrition situation in Pakistan (as described in the 2001 document)
Access to adequate food is described as a fundamental human right; Pakistan's Vision 2025 goals (with UNICEF support) aim at food that is sufficient, balanced, safe, culturally acceptable and accessible with dignity. Despite this, the nutrition status of most women and children remained poor and basic malnutrition indices changed little over 20 years. The preface states: about 8 million children were malnourished at the start of 2000; one-third of pregnant women were malnourished; on average one-fourth of newborns had low birth weight (LBW); maternal malnutrition affected 34% of pregnant women (severely underweight) and 48% of lactating women had calorie intake below 70% of the recommended level; vitamin A deficiency affected 30% of children (NWFP micronutrient survey); iron deficiency anaemia (IDA) among children and women of reproductive age was a serious public-health problem; over 70% of the population in the Northern Areas suffered from iodine deficiency disorders (IDD) and up to 40 million people in the country might be affected. Malnutrition is called a major constraint on national development; an intensive nutrition-education campaign across planning, health, population welfare, agriculture, education, industry, private sector and NGOs was recommended. The national dietary intake pattern was below the FAO-recommended level.
The updated table is meant as reference material for policy makers, researchers, programme planners and managers, meal planners, dietary counsellors, communicators and households, and as a basis for food-based nutrition planning and education, especially for women and children.

## Table 1: Desirable dietary pattern (FAO vs Pakistan 1999 intake vs 2000 benchmark)
Food item: FAO (1988) % share of calories / grams per day | 1999 dietary intake pattern (FBS 1990 household survey) % calories / grams | 2000 benchmark adopted for Pakistan % calories / grams.
Cereals: 40.0% / 240 g | 58.4% / 348 g | 52.0% / 314 g.
Pulses: 6.0% / 38 g | 2.4% / 14 g | 5.0% / 31 g.
Animal products: 20.0% / 200 g | 8.3% / 80 g | 15.0% / 148 g.
Added fats: 10.0% / 23 g | 15.4% / 37 g | 10.0% / 23 g.
Sugar: 12.0% / 65 g | 11.6% / 66 g | 12.0% / 67 g.
Vegetables and fruits: 10.0% / 350 g | 3.1% / 108 g | 6.0% / 220 g.
Others: 1.0% / 30 g | - / 2 g | - / -.
Totals: FAO 2100 kcal and 71.5 g protein; 1999 intake 1900 kcal and 53.2 g protein; 2000 benchmark 2150 kcal and 66.8 g protein.
Three steps for developing a desirable consumption pattern: consider recommended desirable patterns as the basis of requirement; review the prevailing consumption pattern (market basket, consumption/nutrition surveys); project demand at individual and national level for the target year from food requirement and population growth.

## Table 2: Pakistani food basket based on 2100 calories (grams per person per day)
Wheat (atta) 300 g; rice 60 g; other cereals 15 g; pulses 30 g; meat products 40 g; dairy products 150 g; fats 30 g; sugar 50 g; fruits and vegetables 100 g.

## Table 3: Recommended Daily Allowances (RDA) for the Pakistani population (source: Khan and Khan, Nutrition in Growth and Health, Islamabad 1980)
Columns: weight (kg), energy (kcal), protein (g), vitamin A (RE), vitamin D (ug), iron (mg), iodine (ug), zinc (mg).
Children both sexes 0-1 year: 7.3 kg, 820 kcal, 12 g protein, vit A 350, vit D 10, iron 15, iodine 50, zinc 15.
Children 1-3 years: 11.9 kg, 1250 kcal, 23 g, 400, 10, 20, 90, 15.
Children 3-5 years: 15.9 kg, 1510 kcal, 26 g, 400, 8.3, 20, 90, 15.
Children 5-7 years: 19.6 kg, 1710 kcal, 30 g, 400, 4.2, 20, 90, 15.
Children 7-10 years: 25.9 kg, 1880 kcal, 38 g, 400, 2.5, 25, 120, 15.
Boys 10-12 years: 34.0 kg, 2170 kcal, 50 g, 500, 2.5, 35, 120, 15.
Boys 12-14 years: 43.2 kg, 2360 kcal, 64 g, 600, 2.5, 35, 150, 15.
Boys 14-16 years: 54.5 kg, 2620 kcal, 75 g, 600, 2.5, 30, 150, 15.
Boys 16-19 years: 63.6 kg, 2820 kcal, 84 g, 600, 2.5, 30, 150, 15.
Girls 10-12 years: 35.4 kg, 1925 kcal, 52 g, 500, 2.5, 30, 120, 15.
Girls 12-14 years: 44.2 kg, 2040 kcal, 62 g, 600, 2.5, 30, 150, 15.
Girls 14-16 years: 51.5 kg, 2135 kcal, 69 g, 550, 2.5, 20, 150, 15.
Girls 16-19 years: 54.6 kg, 2150 kcal, 66 g, 500, 2.5, 20, 150, 15.
Men, moderately active, average 25 years: 55.0 kg, 2550 kcal, protein 0.57 g/kg body weight, vit A 750, vit D 2.5, iron 20, iodine 150, zinc 15.
Women, moderately active, childbearing age: 46.0 kg, 2160 kcal, protein 0.52 g/kg, vit A 750, vit D 2.5, iron 30, iodine 150, zinc 20.
Pregnant women: add +350 kcal and +10 g protein; vit A 750, vit D 10.0, iron 40, iodine 200, zinc 20.
Lactating women: add +350 kcal and +26 g protein; vit A 1200, vit D 10.0, iron 30, iodine 200, zinc 25.
Requirements vary by age, sex, physical activity and physiological state; energy needs are higher in pregnancy, lactation, infection and convalescence and with higher activity.

## Growth chart (Figure 1)
The growth chart ("Road to Health", source Khan and Khan 1980) is a tool for nutritionists and health workers to assess and promote healthy child growth from birth to 5 years (weight in kg against age in months). The upper reference curve is the WHO-recommended median for boys and the lower line is the 3rd centile for girls (European data). A child growing satisfactorily follows a growth rate similar to the reference curve.

## Introduction
Satisfying hunger alone is not enough for health; a diet balanced in quantity and quality (nutrients) is needed. Food composition data are used for health, consumption surveys, meal planning, food processing, health assessment, dietary counselling, epidemiology, food safety, food assistance, trade and consumer choice; tables differ by country because foods differ. After independence Pakistan used USA or FAO tables. A Pakistani food composition table was developed in 1985 and reprinted in 1991 due to demand; because food habits changed over fifteen years and new analytical instruments became available, it was revised in 2001. Micronutrients zinc, iodine, vitamin A, beta-carotene and cholesterol were newly included. The revision also gives recipes and nutrient data for weaning and supplementary food mixes made from local foods for infants and children of low-income families, and the nutrient composition of seventeen (17) popular traditional dishes.

## Sources of data and methodology (how values were measured)
This section explains how the nutrient values were measured / analysed / determined in the laboratory (analytical methods, techniques, instruments, sampling).
Data came from analyses by various laboratories in Pakistan and elsewhere; variation between laboratories was checked. Weaning/supplementary mixes and traditional dishes were prepared and analysed at NWFP Agricultural University, Peshawar, using recipes from common home methods. Besides proximate composition, Ca, P, Fe, thiamin (B1), riboflavin (B2), niacin and ascorbic acid, foods were analysed for zinc, iodine, beta-carotene, vitamin A and cholesterol.
Sampling: samples of each commodity were bought from various markets and mixed into a composite sample; solids were powdered in a dry mill and stored in airtight bottles labelled with name and date; liquids were homogenised; perishables were frozen and analysed quickly. Methods follow AOAC (1994).
Energy: adiabatic bomb calorimeter. Moisture: direct heating at 110 C in a precision oven. Protein: Kjeltec auto-analyser; nitrogen multiplied by a conversion factor. Crude fat (ether extract): Labconco Soxtec apparatus with petroleum ether (BP 40-60 C). Crude fibre: Tecator Fibertec system. Ash: ignition at 550-600 C in a Thermolyne 1500 furnace until white-grey ash. Carbohydrate: by difference (100 minus moisture, protein, fat, ash and crude fibre). Phosphorus: acid digestion and Spectronic-20 colorimeter. Calcium, iron and zinc: Perkin Elmer atomic absorption spectrophotometer after wet digestion with nitric and perchloric acid (Ca 422.7 nm, Fe 248.3 nm, Zn 274.5 nm). Iodine: spectrophotometric and ion-selective electrode methods. Thiamin and riboflavin: fluorescence of thiochrome and lumichrome with a Turner 450 fluorometer (AOAC 1994). Niacin: alkaline hydrolysis with calcium hydroxide, cyanogen bromide reaction, Gallenkamp colorimeter at 470 nm. Vitamin C: 2,6-dichlorophenol-indophenol dye method. Vitamin A and beta-carotene: standards from Sigma (St. Louis, USA); extraction with ethanol, potassium hydroxide, ascorbic acid and petroleum ether; analysed by HPLC (Perkin Elmer 250 isocratic LC pump, Rheodyne 7125-075 injector, LC-290 variable-wavelength detector, PE Nelson integrator). Cholesterol: gas-liquid chromatography at column temperature 220-250 C.

## Appendix 18: Statistical comparison of the 2001 table with the 1985 table
Analysis used SPSS and Excel (means, standard deviations, coefficients of variation, mean differences, paired comparison t-test). Proximate composition: for cereals mean energy fell from 324.52 kcal (1985) to 320.91 kcal (2001), a change of 3.61 that is not significant (t = 0.89); CV 19.45 in 2001 vs 17.94 in 1985. Legumes and nuts & dry fruits showed significant energy changes (5% and 10% level). Moisture changed highly significantly in roots & tubers and dairy products. Protein changed significantly in nuts & dry fruits and eggs. Fat and carbohydrate changed significantly in fruits and condiments; sweets showed a significant fat difference. Fibre differed in cereals and condiments; ash differed in nuts and dry fruits. Minerals and vitamins: calcium changed significantly in vegetables and meat; phosphorus in condiments, nuts and meat; iron in fruits; thiamin in legumes; riboflavin in vegetables; niacin in vegetables and meat; vitamin C in nuts, dairy and fish; no significant beta-carotene difference. Zinc, iodine, vitamin A and cholesterol were not compared because they were not reported in 1985. Conclusion: differences may come from varietal differences in samples, different analytical methods and errors, and changes over the 16-year period.

## Weaning and supplementary food mixes: background
Protein-energy malnutrition (PEM) is widespread among Pakistani children (56% prevalence cited) because of inadequate food, illiteracy, poverty, unsafe water, poor sanitation and poor weaning/feeding practices; infants and pre-school children are most vulnerable. Children also suffer vitamin A, iodine and iron deficiencies. PEM reduces resistance to infection, raises child mortality and can permanently retard physical and mental growth. The best time to introduce solid food is 4-6 months, but many Pakistani mothers delay solids until 1 to 1.5 years, contributing to PEM and child deaths. Recommendation: introduce weaning food at about 4-6 months and continue breastfeeding up to 2 years. Because commercial weaning foods are expensive, low-cost protein- and energy-rich mixes were formulated from local plant foods for infants (about 6 months to 1 year) and children (2-6 years); cereals were combined with milk or legumes to improve protein quality.

## Weaning food 1: Kitchri (khichri) - rice and mung daal
Ingredients: rice 60 g; daal mung 30 g; iodized salt to taste; fat/oil fortified with vitamin A 5 g. Method: clean, wash and soak rice and daal for half an hour; cook with one cup of water and iodized salt on medium flame 20-25 minutes until soft; mash and add one teaspoon of hot oil/fat; serve warm. Nutrients per 100 g: energy 300 kcal; protein 11.4 g; fat 5.2 g; calcium 120 mg; phosphorus 500 mg; iron 6 mg.

## Weaning food 2: Rice Kheer
Ingredients: rice 30 g; milk 120 ml; sugar 5 g. Method: wash and soak rice half an hour; cook with half a cup of water 20-25 minutes until soft; mash; add milk and sugar and cook 10 minutes until creamy; serve warm. Per 100 g: energy 220 kcal; protein 5.2 g; fat 3.0 g; calcium 150 mg; phosphorus 180 mg; iron 3 mg.

## Weaning food 3: Feerni (semolina pudding)
Ingredients: wheat flour suji (semolina) 20 g; milk 120 ml; sugar 5 g. Method: dry-fry suji until brown; add milk and sugar and cook 10-15 minutes until soft and creamy; serve warm. Per 100 g: energy 200 kcal; protein 5.2 g; fat 3.0 g; calcium 150 mg; phosphorus 250 mg; iron 3 mg.

## Weaning food 4: Wheat Dalia (porridge)
Ingredients: dalia (shredded wheat) 20 g; milk 120 ml; sugar 5 g; water 200 ml. Method: clean and soak dalia half an hour; cook with 1 cup water on low flame 15-20 minutes until tender; add milk and sugar; serve warm. Per 100 g: energy 400 kcal; protein 8.4 g; fat 6.0 g; calcium 300 mg; phosphorus 380 mg; iron 2 mg.

## Weaning food 5: Banana Kheer
Ingredients: banana 80 g; milk 120 ml; sugar 5 g. Method: mash peeled banana, add boiled milk and sugar, mix to creamy consistency and serve. Per 100 g: energy 200 kcal; protein 3.0 g; fat 2.8 g; calcium 160 mg; phosphorus 140 mg; iron 1.5 mg.

## Supplementary food mix Recipe 1 (wheat flour + roasted channa)
Ingredients: wheat flour 30 g; roasted channa (chickpea) 30 g; fat/oil 10 g; gur, raw sugar or refined sugar 30 g. Method: fry wheat flour in oil until brown; grind channa and sugar; mix with the fried flour. Per 100 g: energy 460 kcal; protein 10.4 g; fat 12.0 g; calcium 52 mg; phosphorus 160 mg; iron 4 mg.

## Supplementary food mix Recipe 2 (wheat flour + groundnuts)
Ingredients: wheat flour 40 g; groundnuts 40 g; gur, raw or refined sugar 20 g. Method: fry wheat flour; grind roasted groundnuts and sugar; mix with the fried flour. Per 100 g: energy 520 kcal; protein 13.8 g; fat 12.2 g; calcium 60 mg; phosphorus 260 mg; iron 3 mg.

## Supplementary food mix Recipe 3 (daal channa + groundnut)
Ingredients: daal channa 35 g; groundnut 35 g; gur, raw or refined sugar 30 g. Method: grind roasted daal channa, roasted groundnut and sugar together and serve. Per 100 g: energy 610 kcal; protein 16.4 g; fat 15.8 g; calcium 100 mg; phosphorus 200 mg; iron 4 mg.

## Supplementary food mix Recipe 4 (wheat flour + groundnut + daal mung)
Ingredients: wheat flour 30 g; groundnut 20 g; daal mung 20 g; gur, raw or refined sugar 30 g. Method: fry wheat flour until brown; roast daal mung and groundnuts; grind them with sugar and mix with the fried flour. Per 100 g: energy 440 kcal; protein 14.1 g; fat 11.7 g; calcium 65 mg; phosphorus 170 mg; iron 3 mg.

## Traditional foods: background
Traditional dishes are popular for taste, cooking methods, low cost and availability in homes and local restaurants; 70-80% of the population relies on them (Messer and Kuhnlein 1986) even though some young high-income people prefer burgers and pizzas. Common Pakistani dishes include chapati, curries (meat, lentil), kofta, shami kabab, pulao, biryani, haleem and sweets such as zarda, kheer and halwa. Nutrient composition of 17 traditional dishes was determined, along with ingredients and preparation methods (Appendices 1-17).

## Bibliography (summary)
The document cites about 80 references, including AOAC (1994) Official Methods of Analysis; FAO (1988) Regional Expert Consultation on the Asian Network for Food and Nutrition; Khan and Khan (1980) Nutrition in Growth and Health; Hussain (1983); Messer and Kuhnlein (1986); WHO (1993, 1995) reports on iodine deficiency and physical status/anthropometry; US Department of Agriculture Agriculture Handbook No. 8 (Composition of Foods: dairy and egg products; fats and oils; poultry products); Pakistani journal papers (Pak. J. Sci. Ind. Res., Pak. J. Sci. Res., Agriculture Pakistan) on composition of local foods.

## Traditional dish recipe: Chapati (Appendix-1)
Ingredients: wheat flour 1 cup (200 g); iodized salt 1/2 teaspoon (12 g as printed); water as needed to make a dough.
Method: Add iodized salt to flour and knead with water until the dough is soft. Leave 5-10 minutes. Make small round balls and press them into chapatis (round flat bread). Bake on an iron plate (tawa) at medium flame.

## Traditional dish recipe: Daal Masoor Curry (red lentil curry) (Appendix-2)
Ingredients: lentil (daal masur) 1 cup (250 g); ghee/oil 4 tablespoons (40 g); garlic crushed 3 cloves (3 g). Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1/2 teaspoon (2 g); turmeric powder 1/4 teaspoon (1 g); cumin seeds 1/2 teaspoon (2 g); water 4-5 cups (1000-1200 ml).
Method: Soak lentil in 2 cups of water for one hour. Add all the spices and the rest of the water and cook until tender; mix well with a spoon. Brown garlic in oil, add cumin seeds, pour over the prepared lentil. Serve hot with rice or chapati.

## Traditional dish recipe: Alu Gosht (potato with meat) (Appendix-3)
Ingredients: meat (beef) 250 g; ghee/oil 5 tablespoons (50 g); potatoes cut into pieces 2 medium (200 g); onion chopped 1 medium (100 g); tomato chopped 1 medium (100 g); garlic crushed 5 cloves (5 g); ginger paste 1 piece (2 g); coriander leaves 2 teaspoons (2 g). Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1/2 teaspoon (2 g); coriander powder 1 teaspoon (4 g); garam masala powder 1/2 teaspoon (2 g); water 5-6 cups (1200-1500 ml).
Method: Fry onions, garlic and ginger in oil. Add meat, tomatoes and all the spices with 2 cups of water. Cook until meat is almost tender. Add potatoes and remaining water; cook till potatoes are tender and gravy thickens. Sprinkle garam masala and coriander leaves and serve hot.

## Traditional dish recipe: Kalool (kidney beans curry) (Appendix-4)
Ingredients: red kidney beans 2 cups (500 g); onion chopped 1 medium (100 g); garlic crushed 5 cloves (5 g); tomatoes chopped 2 medium (150 g); ghee/oil 4 tablespoons (40 g). Spices: coriander leaves 2 teaspoons (4 g); iodized salt 1 teaspoon (4 g); red chilli powder 1 teaspoon (4 g); coriander powder 1 teaspoon (4 g); baking soda 1 teaspoon (4 g); water 5-6 cups (1200-1500 ml).
Method: Soak beans in water with soda for 2 hours. Boil until beans are tender. Fry onions and garlic in oil, mix in tomatoes and all the spices, and cook until tomatoes are tender. Add the boiled beans and cook 5-10 minutes. Sprinkle coriander leaves and serve hot.

## Traditional dish recipe: Kofta (meat balls) (Appendix-5)
For kofta: minced meat (beef) 250 g; onion 1 medium (100 g); green chillies 2 (15 g); ginger 1 piece (2 g); iodized salt 1/2 teaspoon (2 g); chilli powder 1/2 teaspoon (2 g); garam masala 1/2 teaspoon (2 g); chickpea powder 2 teaspoons (8 g); poppy seed powder 1/2 teaspoon (2 g).
For curry: ghee/oil 5 tablespoons (50 g); onion chopped 1 medium (100 g); tomato chopped 1 medium (100 g); garlic crushed 5 cloves (5 g); ginger paste 1 piece (2 g); coriander 2 teaspoons (2 g); iodized salt 1/2 teaspoon (2 g); red chilli powder 1/2 teaspoon (2 g); turmeric 1/4 teaspoon (1 g); coriander 1 teaspoon (4 g); garam masala 1/2 teaspoon (2 g); water 4-5 cups (1000-1200 ml).
Method: Chop all kofta ingredients in an electric chopper for 4-5 minutes and make small meat balls. For the curry, fry onions, garlic and ginger in oil; add all the spices and tomatoes with 1/2 cup of water and cook till onion and tomatoes are tender. Add the meat balls and cook for half an hour. Sprinkle garam masala and coriander leaves and serve hot.

## Traditional dish recipe: Pulao Gosht (rice with beef) (Appendix-6)
Ingredients: beef 250 g; rice 3 cups (400 g); ghee/oil 5 tablespoons (50 g); onion chopped 1 medium (100 g); garlic crushed 5 cloves (5 g); ginger paste 1 piece (2 g); tomato chopped 1 medium (100 g). Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1/2 teaspoon (2 g); garam masala powder 1/2 teaspoon (2 g); water 9-10 cups (1500-2000 ml).
Method: Boil meat with water, iodized salt and garlic until nearly tender; take it out of the soup (yakhni) and set aside. Brown onions in oil; add ginger, tomatoes, meat and all the spices and fry the meat well. Add rice and soup and cook until all the water is absorbed and the rice is done. Serve hot.

## Traditional dish recipe: Shami Kabab (Appendix-7)
Ingredients: minced meat (beef) 500 g; daal channa 1 cup (250 g); onion 1 medium (100 g); garlic 8 cloves (8 g); ginger 1 large piece (10 g); ghee/oil 4 tablespoons (40 g); eggs 2. Spices: iodized salt 2 teaspoons (8 g); red chilli powder 1.5 teaspoons (6 g); coriander powder 2 teaspoons (8 g); garam masala powder 1 teaspoon (4 g); water 4 cups (1000 ml).
Method: Boil minced meat, daal channa, onion, ginger and garlic with water and all the spices till meat and daal are tender and the water dries. Chop in an electric chopper for 4-5 minutes. Make small round cakes, dip in beaten egg and fry in oil till brown. Serve hot.

## Traditional dish recipe: Chapal Kabab (chapli kabab) (Appendix-8)
Ingredients: minced meat (beef) 250 g; onion chopped 2 medium (150 g); green chillies chopped 2 (20 g); ghee/oil 4 tablespoons (40 g); eggs 2. Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1 teaspoon (4 g); coriander powder 1 teaspoon (4 g); garam masala powder 1/2 teaspoon (2 g).
Method: Add all the ingredients to the minced meat and mix well. Make medium-size round cakes and fry them well in oil. Serve hot.

## Traditional dish recipe: Chicken Curry (Appendix-9)
Ingredients: chicken 500 g; ghee/oil 10 tablespoons (100 g); onion chopped 2 medium (200 g); tomatoes chopped 2 medium (200 g); garlic crushed 10 cloves (10 g); ginger crushed 1 piece (5 g). Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1 teaspoon (4 g); coriander powder 1 teaspoon (4 g); turmeric powder 1/4 teaspoon (1 g); garam masala powder 1/2 teaspoon (2 g); water 2 cups (500 ml).
Method: Fry chicken pieces in oil and keep aside. In the same oil fry onions, ginger and garlic. Add spices and tomatoes and fry well until it resembles a paste. Add chicken and cook until almost tender. Add water and simmer 10 minutes. Add garam masala and coriander leaves and serve hot.

## Traditional dish recipe: Haleem (Appendix-10)
Ingredients: beef (boneless) 1000 g; mung daal 1 cup (125 g); masur daal 1 cup (125 g); channa daal 1 cup (125 g); mash daal 1 cup (125 g); crushed wheat grains (dalia) 1 cup (125 g); crushed oat grains 1 cup (125 g); rice 1/2 cup (50 g); ghee/oil 8 tablespoons (80 g); onion chopped 3 medium (150 g); tomatoes chopped 3 medium (150 g); garlic 10 cloves (10 g); ginger crushed 2 pieces (10 g); mint leaves (8 g); lemon 2. Spices: iodized salt 2 teaspoons (8 g); red chilli powder 1.5 teaspoons (6 g); coriander powder 2 teaspoons (8 g); turmeric powder 1/2 teaspoon (2 g); garam masala 1/2 teaspoon (4 g); water 2 cups (500 ml).
Method: Boil all daals till tender, mash and keep aside. Fry 1 onion and garlic in half of the oil. Add meat, tomatoes, the rest of the water and all the spices; cook till meat is tender. Add mashed daals and mash again with the meat. Fry the rest of the onions in oil and pour over the prepared haleem. Garnish with mint leaves and lemon and serve hot.

## Traditional dish recipe: Machlee (fried fish) (Appendix-11)
Ingredients: fish cleaned and cut into pieces, 1 medium (500 g); ghee/oil 8 tablespoons (80 g); garlic crushed 15 cloves (15 g). Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1/2 teaspoon (2 g); coriander powder 1 teaspoon (4 g); garam masala 1/2 teaspoon (2 g); ajwain 1/4 teaspoon (1 g); vinegar 4 tablespoons (40 ml).
Method: Salt the fish with iodized salt, let stand for one hour, then wash thoroughly. Mix all spices with crushed garlic and vinegar, add to the fish and mix well. Fry in hot oil until brown. Serve hot.

## Traditional dish recipe: Sajji (roasted meat) (Appendix-12)
Ingredients: lamb's leg 1 piece (500 g); iodized salt 3 teaspoons (12 g); ghee/oil 4 tablespoons (40 g).
Method: Salt the lamb's leg with iodized salt and pierce a rod through it. Light a coal fire and arrange the lamb's leg around it. Rub oil on the leg from time to time. When the meat is well done, take it off the rod and serve hot.

## Traditional dish recipe: Biryani (rice with meat) (Appendix-13)
Ingredients: chicken meat 250 g; rice 2 cups (200 g); onion chopped 1 medium (100 g); tomato chopped 1 medium (100 g); garlic crushed 5 cloves (5 g); potato cut into pieces 1 small (80 g); ghee/oil 5 tablespoons (50 g). Spices: iodized salt 1 teaspoon (4 g); red chilli powder 1/2 teaspoon (2 g); coriander powder 1 teaspoon (4 g); turmeric powder 1/4 teaspoon (1 g); garam masala powder 1 teaspoon (4 g); water 8 cups (2000 ml).
Method: Fry onion and garlic in oil. Add all the spices, meat and tomatoes and cook well. Add two cups of water and the potatoes and cook until meat and potatoes are tender; set aside. Cook rice in water until half done, strain and set aside. Mix rice and meat and cook over low heat for 30 minutes. Serve hot.

## Sweet dish recipe: Halwa Suji (semolina halwa) (Appendix-14)
Ingredients: semolina (suji) 150 g; ghee 10 tablespoons (100 g); sugar 12 tablespoons (120 g); cardamom 1 teaspoon (4 g); water 2 cups (500 ml).
Method: Fry cardamom in ghee. Add semolina and fry well till golden brown. Add sugar and fry well. Add hot water and simmer for 15-20 minutes till cooked. Serve hot.

## Sweet dish recipe: Zarda (sweet rice) (Appendix-15)
Ingredients: rice 2 cups (250 g); sugar 1.5 cups (200 g); ghee/oil 5 tablespoons (50 g); cardamom 1/2 teaspoon (2 g); almonds and pistachio 5 tablespoons (50 g); orange food colour (1 g); water 4 cups (1000 ml).
Method: Boil rice with food colour in 8 glasses of water till half done; strain and set aside. Fry cardamom in oil, add sugar and a little water. Add rice and simmer on low flame for 10-15 minutes. Add almonds and pistachio on top and serve hot.

## Sweet dish recipe: Kheer (rice pudding) (Appendix-16)
Ingredients: whole milk 2 cups (500 ml); cream 1/2 cup (125 g); sugar 1/2 cup (125 g); rice 1 cup (100 g); cardamom 1/2 teaspoon (2 g); almond and pistachio 2 tablespoons (20 g); water 2 cups (500 ml).
Method: Boil rice in water. Mash rice and add milk and cream; cook till creamy. Add sugar and cook well. Add cardamom, almonds and pistachio. Chill and serve.

## Sweet dish recipe: Halwa Gajjar (carrot halwa) (Appendix-17)
Ingredients: red carrots shredded 3-4 (500 g); sugar 1 cup (250 g); ghee 1.5 cups (250 g); milk 4 cups (1000 ml); cardamom 1/2 teaspoon (2 g); almond and pistachio 2 tablespoons (20 g).
Method: Boil carrots with milk till the milk dries and carrots are tender. Add sugar and cook well. Add ghee and cardamoms and cook till the mixture leaves ghee. Add almonds and pistachio and serve hot.
"""

# ----------------------------------------------------------------------------
# Parse embedded data
# ----------------------------------------------------------------------------
def _num(x):
    x = x.strip()
    if x in ("", "-"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def _fmt(v):
    if v is None:
        return "not determined (-)"
    return f"{v:g}"


def load_foods():
    foods = []
    for line in FOOD_DATA.strip().splitlines():
        p = line.split("|")
        if len(p) != 24:
            raise ValueError(f"Bad FOOD_DATA row ({len(p)} fields): {line}")
        f = {
            "sr": int(p[0]), "cat": p[1], "english": p[2], "urdu": p[3], "scientific": p[4],
            "values": {k: _num(p[5 + i]) for i, (k, *_r) in enumerate(NUTRIENTS)},
        }
        foods.append(f)
    return foods


def load_trad():
    keys = ["energy", "moisture", "protein", "fat", "carb", "fibre", "ash", "calcium", "iron", "vitc"]
    dishes = []
    for line in TRAD_DATA.strip().splitlines():
        p = line.split("|")
        dishes.append({"no": int(p[0]), "name": p[1], "values": {k: _num(v) for k, v in zip(keys, p[2:])}})
    return dishes


FOODS = load_foods()
DISHES = load_trad()
FOOD_BY_SR = {f["sr"]: f for f in FOODS}

# ----------------------------------------------------------------------------
# Build knowledge chunks
# ----------------------------------------------------------------------------
def food_display_name(f):
    name = f["english"]
    if f["urdu"]:
        name += f" ({f['urdu']})"
    return name


def food_chunk(f):
    v = f["values"]
    lines = [
        f"FOOD ITEM Sr. No. {f['sr']} - {f['english']}",
        f"Food group: {f['cat']}) {CATEGORIES[f['cat']]}",
        f"Urdu name: {f['urdu'] or 'not given in table'} | Scientific name: {f['scientific'] or 'not given in table'}",
    ]
    if f["sr"] in ALIASES:
        lines.append("Also searched as: " + ALIASES[f["sr"]])
    lines.append("Composition per 100 g edible portion:")
    lines.append("; ".join(f"{NUT[k][0]} {_fmt(v[k])} {NUT[k][1] if v[k] is not None else ''}".strip()
                           for k, *_ in NUTRIENTS))
    if f["sr"] in NOTES:
        lines.append("Note: " + NOTES[f["sr"]])
    lines.append(f"Source: {SOURCE}, proximate/mineral/vitamin table, row {f['sr']}.")
    return "\n".join(lines)


def parse_kb_sections(text):
    sections = []
    for block in re.split(r"\n(?=## )", "\n" + text.strip()):
        block = block.strip()
        if not block:
            continue
        title = block.splitlines()[0].lstrip("# ").strip()
        sections.append((title, block.lstrip("# ").strip()))
    return sections


KB_SECTIONS = parse_kb_sections(KB_TEXT)


def dish_chunk(d):
    v = d["values"]
    recipe = ""
    for title, body in KB_SECTIONS:
        if "dish recipe" in title.lower() and f"(appendix-{d['no']})" in title.lower():
            recipe = body.split("\n", 1)[1] if "\n" in body else ""
            break
    parts = [
        f"TRADITIONAL DISH No. {d['no']} - {d['name']}",
        "Nutrient composition per 100 g edible portion: "
        f"Energy {_fmt(v['energy'])} kcal; Moisture {_fmt(v['moisture'])} g; Protein {_fmt(v['protein'])} g; "
        f"Fat {_fmt(v['fat'])} g; Carbohydrates {_fmt(v['carb'])} g; Fibre {_fmt(v['fibre'])} g; Ash {_fmt(v['ash'])} g; "
        f"Calcium {_fmt(v['calcium'])} mg; Iron {_fmt(v['iron'])} mg; Vitamin C {_fmt(v['vitc'])} mg.",
    ]
    if recipe:
        parts.append(f"Ingredients and method of preparation (Appendix-{d['no']}): {recipe}")
    parts.append(f"Source: {SOURCE}, Traditional Foods section.")
    return "\n".join(parts)


def ranking_text(nut_key, items, highest=True, n=15, label_extra=""):
    """items: list of (name, value). Returns a ranked list string."""
    label, unit = NUT[nut_key] if nut_key in NUT else (nut_key, "")
    vals = [(nm, val) for nm, val in items if val is not None]
    vals.sort(key=lambda x: x[1], reverse=highest)
    word = "HIGHEST" if highest else "LOWEST"
    head = f"RANKING computed from the table: foods with the {word} {label} per 100 g{label_extra}"
    body = "; ".join(f"{i + 1}. {nm}: {val:g} {unit}" for i, (nm, val) in enumerate(vals[:n]))
    return f"{head}\n{body}\n(Foods with '-' / not determined values are excluded.)"


def category_chunk(cat):
    items = [f for f in FOODS if f["cat"] == cat]
    rows = []
    for f in items:
        v = f["values"]
        rows.append(f"#{f['sr']} {food_display_name(f)}: {_fmt(v['energy'])} kcal, protein {_fmt(v['protein'])} g, "
                    f"fat {_fmt(v['fat'])} g, carbs {_fmt(v['carb'])} g, fibre {_fmt(v['fibre'])} g, "
                    f"calcium {_fmt(v['calcium'])} mg, iron {_fmt(v['iron'])} mg, vit C {_fmt(v['vitc'])} mg")
    def avg(k):
        xs = [f["values"][k] for f in items if f["values"][k] is not None]
        return f"{sum(xs) / len(xs):.1f}" if xs else "n/a"
    summary = ", ".join(f"{NUT[k][0]} {avg(k)} {NUT[k][1]}" for k in ("energy", "protein", "fat", "carb", "fibre", "iron", "calcium"))
    return (f"FOOD GROUP {cat}) {CATEGORIES[cat]} - all {len(items)} items in the table (per 100 g):\n"
            + "\n".join(rows) + f"\nGroup averages (computed): {summary}.\nSource: {SOURCE}.")


def build_chunks():
    chunks = []  # dicts: id, text, kind, ref

    for f in FOODS:
        chunks.append({"id": f"food-{f['sr']}", "text": food_chunk(f), "kind": "food", "ref": f["sr"]})
    for d in DISHES:
        chunks.append({"id": f"dish-{d['no']}", "text": dish_chunk(d), "kind": "dish", "ref": d["no"]})
    for title, body in KB_SECTIONS:
        if "dish recipe" in title.lower():
            continue  # traditional-dish recipes are merged into the dish chunks
        cid = "kb-" + re.sub(r"[^a-z0-9]+", "-", title.lower())[:60]
        chunks.append({"id": cid, "text": body + f"\nSource: {SOURCE}.", "kind": "kb", "ref": title})
    for cat in CATEGORIES:
        chunks.append({"id": f"cat-{cat}", "text": category_chunk(cat), "kind": "category", "ref": cat})
    # Global rankings, so "which food is richest in X" works through plain retrieval too
    for k, label, unit, _ in NUTRIENTS:
        items = [(food_display_name(f), f["values"][k]) for f in FOODS]
        chunks.append({"id": f"rank-high-{k}", "text": ranking_text(k, items, True), "kind": "rank", "ref": k})
    for k in ("energy", "fat", "carb", "cholesterol", "protein"):
        items = [(food_display_name(f), f["values"][k]) for f in FOODS]
        chunks.append({"id": f"rank-low-{k}", "text": ranking_text(k, items, False), "kind": "rank", "ref": k})
    # Traditional dish rankings
    for k in ("energy", "protein", "fat", "carb", "fibre", "calcium", "iron", "vitc"):
        items = [(d["name"], d["values"][k]) for d in DISHES]
        chunks.append({"id": f"rank-dish-{k}", "text": ranking_text(k, items, True, 17, " among the 17 traditional dishes"),
                       "kind": "rank", "ref": k})

    chunks.extend(load_pdf_chunks())
    return chunks


def find_pdf():
    path = os.getenv("PDF_PATH")
    if path and os.path.exists(path):
        return path
    pdfs = sorted(glob.glob(os.path.join(APP_DIR, "*.pdf")))
    return pdfs[0] if pdfs else None


def load_pdf_chunks():
    """Index a text-based PDF if one is present. Scanned PDFs (like the 2001 book) have no text layer."""
    path = find_pdf()
    if not path:
        log.info("No PDF next to app.py - using the built-in transcription of the Pakistan Food Composition Table.")
        return []
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        out, total = [], 0
        for i, page in enumerate(reader.pages):
            text = re.sub(r"[ \t]+", " ", page.extract_text() or "").strip()
            total += len(text)
            for j in range(0, len(text), 1200):
                piece = text[j:j + 1300].strip()
                if len(piece) > 80:
                    out.append({"id": f"pdf-{i + 1}-{j}", "text": f"PDF page {i + 1} ({os.path.basename(path)}):\n{piece}",
                                "kind": "pdf", "ref": i + 1})
        if total < 200:
            log.info("PDF '%s' has %d pages but no text layer (scanned). Built-in transcribed data is used.",
                     os.path.basename(path), len(reader.pages))
            return []
        log.info("Indexed %d text chunks from PDF '%s'.", len(out), os.path.basename(path))
        return out
    except Exception as e:  # never block startup on the optional PDF
        log.warning("Could not read PDF %s: %s", path, e)
        return []


# ----------------------------------------------------------------------------
# Embeddings (fastembed ONNX model; hashing fallback if the download fails)
# ----------------------------------------------------------------------------
class HashingEmbedder:
    """Dependency-free fallback: hashed word + character n-gram vectors."""
    name = "hashing-fallback"

    def __init__(self, dim=1024):
        self.dim = dim

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        t = text.lower()
        feats = re.findall(r"[a-z0-9]+", t)
        for w in list(feats):
            w2 = f" {w} "
            feats += [w2[i:i + 4] for i in range(max(1, len(w2) - 3))]
        for ft in feats:
            h = int(hashlib.md5(ft.encode()).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_docs(self, texts):
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)[None, :]


class FastEmbedder:
    def __init__(self, model_name):
        from fastembed import TextEmbedding
        self.name = model_name
        self.model = TextEmbedding(model_name=model_name, cache_dir=CACHE_DIR, threads=int(os.getenv("EMBED_THREADS", "2")))

    def embed_docs(self, texts):
        return np.array(list(self.model.passage_embed(texts, batch_size=32)), dtype=np.float32)

    def embed_query(self, text):
        return np.array(list(self.model.query_embed([text])), dtype=np.float32)


def make_embedder():
    for attempt in range(3):
        try:
            return FastEmbedder(EMBED_MODEL)
        except Exception as e:
            log.warning("Embedding model load failed (attempt %d/3): %s", attempt + 1, e)
            time.sleep(3)
    log.warning("Falling back to the offline hashing embedder (retrieval still works, slightly less semantic).")
    return HashingEmbedder()


# ----------------------------------------------------------------------------
# Hybrid retriever: FAISS (dense) + BM25 (keywords) + exact food-name matching
# ----------------------------------------------------------------------------
STOP = set("the a an of in is are what which how much many per for and or to does do with on by from it its this that "
           "food foods 100 g gram grams me give tell about compare vs versus than more most less least".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOP]


NUTRIENT_WORDS = {
    "energy": ["energy", "calorie", "calories", "kcal", "calorific"],
    "protein": ["protein", "proteins"],
    "fat": ["fat", "fats", "lipid", "lipids", "fatty"],
    "carb": ["carbohydrate", "carbohydrates", "carb", "carbs"],
    "fibre": ["fibre", "fiber", "roughage"],
    "moisture": ["moisture", "water content"],
    "ash": ["ash"],
    "calcium": ["calcium"],
    "phosphorus": ["phosphorus", "phosphorous"],
    "iron": ["iron", "anaemia", "anemia"],
    "zinc": ["zinc", "zn"],
    "iodine": ["iodine"],
    "thiamin": ["thiamin", "thiamine", "b1"],
    "riboflavin": ["riboflavin", "b2"],
    "niacin": ["niacin", "b3"],
    "vitc": ["vitamin c", "vit c", "vit. c", "ascorbic"],
    "betacarotene": ["beta carotene", "beta-carotene", "carotene", "b-carotene"],
    "vita": ["vitamin a", "vit a", "vit. a", "retinol"],
    "cholesterol": ["cholesterol"],
}
HIGH_WORDS = ["highest", "most", "rich", "richest", "best source", "top", "maximum", "max", "high in", "good source",
              "contain the most", "largest", "greatest"]
LOW_WORDS = ["lowest", "least", "low in", "minimum", "min", "poorest", "smallest", "fewest", "low calorie", "low-calorie",
             "low fat", "low-fat"]
CATEGORY_WORDS = {
    "A": ["cereal", "cereals", "grain", "grains", "flour", "bread"], "B": ["legume", "legumes", "pulse", "pulses", "dal", "daal", "lentils", "beans"],
    "C": ["vegetable", "vegetables", "sabzi", "greens"], "D": ["root", "roots", "tuber", "tubers"],
    "E": ["spice", "spices", "condiment", "condiments", "masala"], "F": ["fruit", "fruits"],
    "G": ["nut", "nuts", "dry fruit", "dry fruits", "seeds"], "H": ["dairy", "milk products"],
    "I": ["meat", "meats"], "J": ["fish", "seafood"], "K": ["egg", "eggs"], "L": ["oil", "oils", "fats and oils", "ghee"],
    "M": ["sweet", "sweets", "sugar", "beverage", "beverages", "drinks"],
}


# Topic keywords -> sections that must be retrieved (robust even without semantic embeddings)
ROUTES = [
    (["measured", "measure", "method", "methods", "methodology", "analysed", "analyzed", "analysis", "determined",
      "technique", "laboratory", "lab", "instrument", "sampling", "aoac"], ["kb-sources-of-data"]),
    (["rda", "daily allowance", "allowances", "requirement", "requirements", "recommended daily", "per day",
      "daily need", "daily needs", "how much should"], ["kb-table-3"]),
    (["dietary pattern", "diet pattern", "food basket", "basket", "fao"], ["kb-table-1", "kb-table-2"]),
    (["weaning", "infant", "infants", "baby", "babies", "complementary", "toddler"], ["kb-weaning-and-supplementary"]),
    (["supplementary", "supplement mix", "food mix", "food mixes"], ["kb-supplementary-food-mix"]),
    (["growth chart", "road to health", "child growth"], ["kb-growth-chart"]),
    (["1985", "statistical", "t test", "t-test", "spss", "compared to 1985"], ["kb-appendix-18"]),
    (["author", "authors", "who prepared", "who made", "published", "publisher", "unicef", "this document", "this book",
      "this table", "contents", "columns"], ["kb-about-the-document"]),
    (["malnutrition", "malnourished", "deficiency", "deficiencies", "low birth weight", "iodine deficiency", "anaemia",
      "anemia", "vision 2025", "preface"], ["kb-preface"]),
    (["traditional", "dishes", "dish"], ["kb-traditional-foods-background"]),
    (["bibliography", "references", "reference"], ["kb-bibliography"]),
]


def _has(phrase, text):
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


class Retriever:
    def __init__(self, chunks, embedder):
        self.chunks = chunks
        self.embedder = embedder
        t0 = time.time()
        vecs = embedder.embed_docs([c["text"] for c in chunks]).astype(np.float32)
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        self.pos = {c["id"]: i for i, c in enumerate(chunks)}
        self._build_name_index()
        log.info("Embedded %d chunks with %s (dim=%d) in %.1fs; FAISS index ready.",
                 len(chunks), embedder.name, vecs.shape[1], time.time() - t0)

    def _build_name_index(self):
        self.names = []  # (phrase, chunk_id)
        for f in FOODS:
            phrases = {f["english"].lower(), f["english"].split("(")[0].strip().lower()}
            if f["urdu"]:
                phrases.add(f["urdu"].split("(")[0].strip().lower())
            for a in ALIASES.get(f["sr"], "").split(","):
                if a.strip():
                    phrases.add(a.strip().lower())
            for p in phrases:
                if len(p) >= 3:
                    self.names.append((p, f"food-{f['sr']}"))
        for d in DISHES:
            base = d["name"].lower()
            for p in {base, base.split("(")[0].strip()} | {x.strip() for x in re.findall(r"\(([^)]*)\)", base)}:
                if len(p) >= 3:
                    self.names.append((p, f"dish-{d['no']}"))
        self.names.sort(key=lambda x: -len(x[0]))

    def name_hits(self, q):
        ql = q.lower()
        hits, used = [], []
        for phrase, cid in self.names:
            if _has(phrase, ql) and not any(phrase in u and phrase != u for u in used):
                if cid not in hits:
                    hits.append(cid)
                used.append(phrase)
        return hits[:6]

    def analytic_chunk(self, q):
        """Computes an exact ranking for 'highest/lowest X (in group Y)' questions."""
        ql = q.lower()
        nut = next((k for k, ws in NUTRIENT_WORDS.items() if any(_has(w, ql) for w in ws)), None)
        if not nut:
            return None
        low = any(_has(w, ql) for w in LOW_WORDS)
        high = any(_has(w, ql) for w in HIGH_WORDS)
        if not (low or high):
            return None
        is_dish = any(_has(w, ql) for w in ["dish", "dishes", "traditional", "recipe", "recipes"])
        if is_dish and nut in ("energy", "protein", "fat", "carb", "fibre", "calcium", "iron", "vitc", "moisture", "ash"):
            items = [(d["name"], d["values"].get(nut)) for d in DISHES]
            return ranking_text(nut, items, not low, 17, " among the 17 traditional dishes")
        cats = [c for c, ws in CATEGORY_WORDS.items() if any(_has(w, ql) for w in ws)]
        pool = [f for f in FOODS if not cats or f["cat"] in cats]
        extra = f" within {', '.join(CATEGORIES[c] for c in cats)}" if cats else " (all 198 foods)"
        items = [(f"{food_display_name(f)} [#{f['sr']}]", f["values"][nut]) for f in pool]
        return ranking_text(nut, items, not low, 12, extra)

    def search(self, query, k=TOP_K):
        n = len(self.chunks)
        qv = self.embedder.embed_query(query).astype(np.float32)
        faiss.normalize_L2(qv)
        _, dense = self.index.search(qv, min(40, n))
        bm = self.bm25.get_scores(tokenize(query))
        sparse = np.argsort(-bm)[:40]
        # Reciprocal-rank fusion
        score = {}
        for rank, i in enumerate(dense[0]):
            if i >= 0:
                score[i] = score.get(i, 0) + 1.0 / (60 + rank)
        for rank, i in enumerate(sparse):
            if bm[i] > 0:
                score[i] = score.get(i, 0) + 1.0 / (60 + rank)
        fused = [self.chunks[i] for i, _ in sorted(score.items(), key=lambda x: -x[1])]

        ordered, seen = [], set()
        for cid in self.name_hits(query):
            c = self.chunks[self.pos[cid]]
            ordered.append(c)
            seen.add(cid)
        ql = query.lower()
        for words, prefixes in ROUTES:
            if any(_has(w, ql) for w in words):
                for c in self.chunks:
                    if c["id"] not in seen and any(c["id"].startswith(p) for p in prefixes):
                        ordered.append(c)
                        seen.add(c["id"])
        for c in fused:
            if c["id"] not in seen:
                ordered.append(c)
                seen.add(c["id"])
        return ordered[:max(k, len(self.name_hits(query)))]


# ----------------------------------------------------------------------------
# Startup: build chunks + embeddings + FAISS in a background thread
# ----------------------------------------------------------------------------
STATE = {"retriever": None, "error": None, "chunks": 0, "embedder": None}
READY = threading.Event()


def build_index():
    try:
        t0 = time.time()
        chunks = build_chunks()
        embedder = make_embedder()
        STATE["retriever"] = Retriever(chunks, embedder)
        STATE["chunks"] = len(chunks)
        STATE["embedder"] = embedder.name
        log.info("Knowledge base ready: %d chunks in %.1fs.", len(chunks), time.time() - t0)
    except Exception as e:
        log.exception("Index build failed")
        STATE["error"] = str(e)
    finally:
        READY.set()


# ----------------------------------------------------------------------------
# Groq LLM
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = f"""You are a nutrition assistant that answers questions using ONLY the "{SOURCE}"
(NWFP Agricultural University Peshawar, UNICEF, Ministry of Planning and Development, Government of Pakistan).

Rules:
- Use only the CONTEXT provided. Quote numbers exactly as given, with units, and say they are per 100 g edible portion.
- Cite the source row, e.g. "(Table row #15)" for foods or "(Traditional dish #6)" for dishes.
- "-" or "not determined" means the table did not report that value - say so; never invent a number.
- For comparisons, use a short markdown table. For calculations (e.g. a 250 g portion, or a meal), show the arithmetic
  from the per-100 g values.
- If a NOTE says a printed value looks like a misprint, mention it.
- If the answer is not in the context, say that this table does not contain it, and suggest a related item it does contain.
- Answer in the user's language (English or Urdu/Roman Urdu). Be concise and practical.
- You may add one line of general nutrition guidance, but clearly mark it as general advice, not from the table.
"""

_client = None


def groq_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            return None
        from groq import Groq
        _client = Groq(api_key=key)
    return _client


def chat_stream(messages):
    client = groq_client()
    if client is None:
        yield ("**GROQ_API_KEY is not set.** Get a free key at https://console.groq.com/keys and set it as an "
               "environment variable (Render: *Environment* tab; Colab: `os.environ['GROQ_API_KEY']=...`).")
        return
    last_err = None
    for model in [GROQ_MODEL, GROQ_FALLBACK]:
        for extra in ({"reasoning_effort": "low", "include_reasoning": False}, {}):
            try:
                stream = client.chat.completions.create(
                    model=model, messages=messages, temperature=0.2,
                    max_completion_tokens=1000, stream=True, **extra)
                got = False
                for part in stream:
                    delta = part.choices[0].delta.content if part.choices else None
                    if delta:
                        got = True
                        yield delta
                if got:
                    return
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                log.warning("Groq call failed (model=%s, extra=%s): %s", model, bool(extra), e)
                if "rate" in msg or "429" in msg or "model" in msg or "decommission" in msg:
                    break  # try the fallback model
                continue
    yield f"\n\nSorry, the language model is unavailable right now ({last_err}). Please try again in a minute."


# ----------------------------------------------------------------------------
# RAG answer
# ----------------------------------------------------------------------------
def history_pairs(history):
    """Supports Gradio 'messages' history (list of dicts) and old tuple history."""
    pairs = []
    if not history:
        return pairs
    if isinstance(history[0], dict):
        user = None
        for m in history:
            content = m.get("content")
            if isinstance(content, list):
                content = " ".join(str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)
            if m.get("role") == "user":
                user = str(content)
            elif m.get("role") == "assistant" and user is not None:
                pairs.append((user, str(content)))
                user = None
    else:
        pairs = [(str(u), str(a)) for u, a in history if u and a]
    return pairs


def build_context(question, history):
    r = STATE["retriever"]
    pairs = history_pairs(history)
    query = question
    if pairs and len(tokenize(question)) <= 6:  # short follow-up like "and its iron?"
        query = pairs[-1][0] + " " + question
    blocks = []
    analytic = r.analytic_chunk(query)
    if analytic:
        blocks.append(("computed-ranking", analytic))
    for c in r.search(query):
        blocks.append((c["id"], c["text"]))
    out, used = [], 0
    for cid, text in blocks:
        if used + len(text) > MAX_CONTEXT_CHARS and out:
            break
        out.append(f"[{cid}]\n{text}")
        used += len(text)
    return "\n\n---\n\n".join(out), [cid for cid, _ in blocks][:len(out)], pairs


def respond(message, history):
    if isinstance(message, dict):  # multimodal textbox safety
        message = message.get("text", "")
    question = (message or "").strip()
    if not question:
        yield "Please type a question about Pakistani foods."
        return
    if not READY.is_set():
        yield "Building the knowledge base (embeddings + FAISS index)... this takes a moment on first start."
        READY.wait(timeout=180)
    if STATE["error"] or STATE["retriever"] is None:
        yield f"The knowledge base failed to load: {STATE['error']}"
        return

    context, ids, pairs = build_context(question, history)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for u, a in pairs[-2:]:
        messages.append({"role": "user", "content": u[:600]})
        messages.append({"role": "assistant", "content": a[:900]})
    messages.append({"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"})

    answer = ""
    for piece in chat_stream(messages):
        answer += piece
        yield answer
    refs = ", ".join(i for i in ids if not i.startswith("computed"))[:300]
    yield answer + f"\n\n<sub>Retrieved: {refs}</sub>"


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
EXAMPLES = [
    "How many calories and how much protein are in chapati?",
    "Which fruits are richest in vitamin C?",
    "Compare iron in spinach, mustard leaves and lentils.",
    "Which legumes have the most protein?",
    "What is the nutrient composition of biryani and how is it prepared?",
    "How much calcium is in 250 ml of cow milk?",
    "Which foods have the highest cholesterol?",
    "What weaning foods are recommended for infants, and their nutrients?",
    "What is the RDA of iron for pregnant women in Pakistan?",
    "Daal masoor mein kitna protein hai?",
]

DESCRIPTION = (
    "Ask anything about the **Food Composition Table for Pakistan (Revised 2001)** - 198 foods x 22 nutrients, "
    "17 traditional dishes with recipes, weaning & supplementary food mixes, RDAs and methodology. "
    "All values are per 100 g edible portion. Powered by FAISS + Groq."
)


def build_ui():
    return gr.ChatInterface(
        fn=respond,
        title="🇵🇰 Pakistan Food Composition Table - AI Assistant",
        description=DESCRIPTION,
        examples=EXAMPLES,
        cache_examples=False,
        flagging_mode="never",
    )


def in_colab():
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def main():
    if not os.getenv("GROQ_API_KEY") and "google.colab" in sys.modules:
        try:  # Colab secrets (when run inside the notebook kernel, e.g. %run app.py)
            from google.colab import userdata
            os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
        except Exception:
            pass
    threading.Thread(target=build_index, daemon=True).start()
    demo = build_ui()
    demo.queue(default_concurrency_limit=4)
    port = int(os.getenv("PORT", "7860"))
    share = os.getenv("SHARE", "1" if in_colab() else "0") == "1"
    log.info("Starting web UI on 0.0.0.0:%d (share=%s)", port, share)
    demo.launch(server_name="0.0.0.0", server_port=port, share=share, show_error=True)


if __name__ == "__main__":
    main()
