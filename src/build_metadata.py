"""Build trial-level metadata for S1 (user_3/toate): track id, genre, day, rating, label.

Output: metadata_s1.csv  (one row per .npy trial)
Genre labels are assigned from track titles (filenames carry no artist). Entries marked
conf='low' must be verified manually by the author.
"""
import os, re, unicodedata, csv, sys

ROOT = os.path.join(os.environ.get('EEG_DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'eeg')), 'S1_main')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'metadata_s1.csv')

PAT = re.compile(r'^(?:(\d+(?:\.\d+)?)_)?(.*?)(?:_(liked|disliked))?_(\d{8})_(\d{6})\.npy$')


def norm(t):
    t = t.replace('_', ' ').strip().lower()
    t = unicodedata.normalize('NFKD', t)
    t = ''.join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r'[^a-z0-9 ]+', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    # unify variants of the same track
    t = t.replace('timeless feat playboi carti', 'timeless feat playboi carti')
    t = re.sub(r'^timeless feat\.? ?playboi carti$', 'timeless feat playboi carti', t)
    if t == '8 1 la 1000':
        t = '1 la 1000'
    return t

# ---------------------------------------------------------------------------
# Genre map (normalized title -> (genre, confidence)).
# Coarse families: hiphop, rnb, pop_intl, pop_ro, latin, phonk, ro_hiphop_indie,
#                  metal (deathcore/metalcore/nu-metal), rock, folk_ro, manele, unknown
# ---------------------------------------------------------------------------
G = {}
def add(genre, conf, *titles):
    for t in titles:
        G[norm(t)] = (genre, conf)

# ----- international pop (liked side mostly)
add('pop_intl', 'high', 'Shape of You', 'Mirrors', 'Umbrella', 'Dark Horse', 'S&M', 'Side To Side',
    'Dangerous Woman', 'One More Night', "Hips Don't Lie (feat. Wyclef Jean)", 'On The Floor',
    'Promiscuous', 'SexyBack (feat. Timbaland)', 'Just Can’t Get Enough',
    "DJ Got Us Fallin' In Love (feat. Pitbull)", 'Give Me Everything (feat. Nayer)', 'Like A G6',
    'My Humps', 'Boom Boom Pow', 'Kiss Me Thru The Phone', 'Whatcha Say', 'Love Me', 'Lush Life',
    'La La La', 'Replay', 'How Deep Is Your Love', "Don't Stop The Music", 'Unforgettable',
    'The Way I Are', 'Me, Myself & I', 'Smack That', 'Dead Man Walking', 'One Dance',
    'São Paulo (feat. Anitta)', 'Starboy', 'Often', 'The Abyss (feat. Lana Del Rey)', 'Work',
    "What's My Name?", 'Only', 'Hotel Room Service', 'I Like It', 'Low (feat. T-Pain)',
    'Yeah! (feat. Lil Jon & Ludacris)', 'My Love (feat. T.I.)', 'Kills', 'Escape', 'Hate Me')
add('pop_intl', 'low', 'The Writer', 'Creep', 'Angel or Alien', 'Black Mamba')

# ----- Romanian pop (key for within-genre analysis)
add('pop_ro', 'high', 'Diamantul', 'Un Deja Vu', 'Obsesie', 'Vina Mea', 'Supergirl')  # web-verified
add('pop_ro', 'medium', "Boy, What's Your Name?", 'Habibi Baby', 'Ce Baiat',
    'Viata are culoare', 'FUHAI', 'Recunoaște Măcar', 'Singura', 'Seara De Seara',
    'Fantasy', 'Nu Știu', 'N-o să Plec', 'Un Nou Început')

# ----- latin / reggaeton / funk
add('latin', 'high', 'Gata (feat. Young Miko)', 'Después De La 1', 'PELIGROSA', 'Cancun')
add('phonk', 'high', 'Automotivo Catucada 1.0 (Super Slowed)', 'PASSO BEM SOLTO - Slowed',
    'BLOODY! - ULTRA SLOWED')

# ----- manele / Romanian folk-pop
add('manele', 'high', 'Eu Iubesc Doua Femei')   # web-verified (Nicolae Guta)
add('manele', 'medium', 'Din Rau in Mai Rau', 'Femei Bautura Necaz Intro',
    'Totu Pe Fata', 'Gypsy Disco', 'Am Iubit Si Eu Odata', 'O Inima Ca A Mea')

# ----- Romanian traditional folk (disliked)
add('folk_ro', 'high', 'Așa Trec Zilele Mele', 'Așa-I Românul', 'Bine-I Sade Mesei Mele',
    'Cantecele mele', 'Chiuleandra', 'Dar-Ar Naiba-N Tine Dragoste', 'Dorul Basarabiei',
    'Dulce-I Vinul', 'Floare De Malin', 'Foaie Verde S-Un Chiper', 'Lasa-Ma Tata Sa Beau',
    'Lasă-Mă Să Beau', 'Lunâ Albâ', 'Nu Mă Bate, Doamne Rău', 'Nu Mă Bate, Doamne, Rău',
    'Nu Mă Lăsa', 'Omule, Nu Mai Gandi', 'Pentru Toți Românii Mei', 'Puiule, Măi Pui De Om',
    'Pușca Și Cureaua Lată', 'Radu Mamii', 'Rău Mă Dor Ochii Mă Dor', 'Tăte Șogorițăle',
    'Un Trandafir Creste La Firida Mea', 'Viaţă, Viaţă', 'Zi-I Vasile, Zi-I')

# ----- rock / classic metal (not deathcore)
add('rock', 'high', 'Enter Sandman', 'Psychosocial', 'Amerika', 'Disposable Teens', 'Harakiri',
    'Unholy Confessions')

# ----- Romanian hip-hop / indie (liked; artists unknown from filename)
add('ro_hiphop_indie', 'medium', '2AM în Floreasca', '4AM în timpuri noi', '3AM', 'Ai Grijă',
    'Uite Scrisoarea', 'dimineața', 'DISPREȚ', 'Club Lights', 'Cu Drag, Călin',
    'ultima noapte de dragoste', 'ține-mă de mână', 'troy & gabriella', 'într-o bună zi',
    'gură de aer', 'rană', 'o să fim bine', 'ochii ei', 'vino-ncoa', 'PENTRU ULTIMA OARĂ',
    'Cireasa De Pe Tort Interlude', 'stfu', 'toronto', 'blond', 'Woah', 'On & On',
    'Modern Slavery', 'The Book of Ra', 'wattba', 'SKELETONS', '1 la 1000', '2', '9', '23',
    'hakuna matata', 'VALIDARE', 'PLUTOSKI', 'ss', 'Bittman Interlude', 'iNGER vs. D3MON',
    'Rock', 'DMT', 'GTA', 'holy', 'Beckham', 'Gang Baby', 'Lyfe', 'Tweaker', 'ILUV', 'Dreamin',
    'Fighting My Demons', 'Streets Made Me A King', 'On The Low', 'Watch (feat. Lil Uzi Vert & Kanye West)')

# web-verified
add('ro_hiphop_indie', 'high', 'Uite Scrisoarea', 'Cu Drag, Călin', 'Club Lights')   # Calinacho (RO rap)
add('metal', 'high', 'Murder8', 'snuff.tape', 'kill.me please')                       # Bodysnatcher, VCTMS (deathcore)

# Everything else on the liked side defaults to hiphop (US/UK rap/trap/R&B-rap),
# everything else on the disliked side defaults to metal (deathcore/metalcore).
DEFAULT = {'liked': ('hiphop', 'medium'), 'disliked': ('metal', 'medium')}

# family = coarser grouping used for leave-genre-out
FAMILY = {'hiphop': 'hiphop', 'ro_hiphop_indie': 'hiphop', 'rnb': 'hiphop',
          'pop_intl': 'pop', 'pop_ro': 'pop', 'latin': 'latin', 'phonk': 'latin',
          'manele': 'folk', 'folk_ro': 'folk', 'metal': 'metal', 'rock': 'metal',
          'unknown': 'unknown'}


def main():
    rows = []
    for lab in ['liked', 'disliked']:
        for f in sorted(os.listdir(os.path.join(ROOT, lab))):
            if not f.endswith('.npy'):
                continue
            m = PAT.match(f)
            if not m:
                print('NOMATCH', lab, f, file=sys.stderr)
                continue
            rating, title, tag, day, tm = m.groups()
            tid = norm(title)
            genre, conf = G.get(tid, DEFAULT[lab])
            rows.append(dict(file=os.path.join(lab, f), label=int(lab == 'liked'), folder=lab,
                             tag=tag or '', rating=rating or '', title=title.replace('_', ' '),
                             track_id=tid, day=day, time=tm, genre=genre,
                             family=FAMILY[genre], genre_conf=conf))
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'wrote {len(rows)} rows -> {OUT}')


if __name__ == '__main__':
    main()
