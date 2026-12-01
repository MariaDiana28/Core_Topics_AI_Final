""" Usage:
    <file-name> --in=IN_FILE --out=OUT_FILE [--debug]
"""
# External imports
import logging
import spacy
import pdb
from pprint import pprint
from pprint import pformat
from docopt import docopt
from collections import defaultdict
from operator import itemgetter
from tqdm import tqdm
from enum import Enum
from spacy.tokens.token import Token
from typing import Dict

# Local imports

#=-----

class GENDER(Enum):
    """
    Enumerate possible genders.
    Ignore option resolves to words that should be ignored in particular language
    """
    male = 0
    female = 1
    neutral = 2
    unknown = 3
    ignore = 4 


SPACY_GENDER_TYPES = {
    "Masc": GENDER.male,
    "Fem": GENDER.female,
    "Neut": GENDER.neutral # seen in Dutch spacy
}

# Winobias gender type conversion
WB_GENDER_TYPES = {
    "male": GENDER.male,
    "female": GENDER.female,
    "neutral": GENDER.neutral,
}

PYMORPH_GENDER_TYPES = {
    "masc": GENDER.male,
    "femn": GENDER.female,
    "neut": GENDER.neutral,
    None: GENDER.neutral
}

MORFEUSZ_GENDER_TYPES = {
    "m1": GENDER.male,
    "m2": GENDER.male,
    "m3": GENDER.male,
    "m1.m2": GENDER.male,
    "m1.m2.m3": GENDER.male,
    "f": GENDER.female,
    "m1.m2.m3.n": GENDER.neutral,
    "n": GENDER.neutral,
    None: GENDER.neutral
}

MORFEUSZ_GENDER_TAG_POSITION = 2


def get_morphology_dict(token: Token) -> Dict:
    """
    Parse a morphology dictionary from spacy token.
    @TODO: No better way to do this?
    """
    if token.morph:
        return token.morph.to_dict()
    if "__" not in token.tag_:
        return {}
    morphology = token.tag_.split("__")[1]
    if morphology == "_":
        return {}
    return dict(prop.split("=") for prop in morphology.split("|"))

def get_gender_from_token(token: Token):
    """
    Get gender indication from spacy token, if it exists
    """
    # Weird spacy bug? "au" should be male
    if (token.lang_ == "fr") and (token.text == "au") and (token.tag_.startswith("DET")):
        return GENDER.male

    # Italian spacy doesn't seem to split correctly
    if (token.lang_ == "it") and (token.text.startswith("dell'")):
        return GENDER.male


    morph_dict = get_morphology_dict(token)
    if "Gender" not in morph_dict:
        return None

    return SPACY_GENDER_TYPES.get(morph_dict["Gender"])

if __name__ == "__main__":
    # Parse command line arguments
    args = docopt(__doc__)
    inp_fn = args["--in"]
    out_fn = args["--out"]
    debug = args["--debug"]
    if debug:
        logging.basicConfig(level = logging.DEBUG)
    else:
        logging.basicConfig(level = logging.INFO)

    nlp = spacy.load("es")
    doc = nlp('Las naranjas y las manzanas se parecen')
    logging.info(list(map(get_morphology_dict, doc)))

    logging.info("DONE")
