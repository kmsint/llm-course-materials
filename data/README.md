# Course datasets

## onegin.txt
A. S. Pushkin, «Евгений Онегин», chapters 1–8, modern orthography, from Russian Wikisource (edition «ПСС 1977 (СО)»). Public domain.

Cleaning (scripted): Wikisource navigation, license banners and editorial notes removed; stanza numbers replaced by a blank line between stanzas; invisible marks and stress accents removed. Line breaks of the verse are kept. 8 chapters, 140,502 characters.

Used by `notebooks/01-bigram-chars.ipynb` and later section-2 notebooks; quiz answers on Stepik depend on this exact file, so do not edit it without updating them.

## pushkin_tales.txt
A. S. Pushkin, five verse tales — «Сказка о попе и о работнике его Балде», «Сказка о царе Салтане», «Сказка о рыбаке и рыбке», «Сказка о мёртвой царевне и о семи богатырях», «Сказка о золотом петушке» — from Russian Wikisource, edition «Полное собрание сочинений в 10 т., 1977—1979, т. 4» (the same edition family as onegin.txt). Public domain (PD-old, as marked on each Wikisource page).

Built by `build_tales.py` (Wikisource API → wikitext of the poem body; illustration and indent templates, footnotes, editorial variants and stress marks removed; line breaks kept; tales separated by a blank line). 53,637 characters; every character also occurs in onegin.txt, so the character tokenizer of the course covers it. Used by `notebooks/14b-minigpt-lora.ipynb`: the first four tales for training, «Золотой петушок» for testing.
