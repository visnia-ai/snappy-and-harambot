"""The soles and palms share DIN 84 M2x6 screws and ISO 7089 M2 washers."""
from din84_hardware import models as catalogue_models


def models():
    catalogue = catalogue_models()
    return {"screw": catalogue["screw_6"], "washer": catalogue["washer"]}
