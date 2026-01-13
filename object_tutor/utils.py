"""
Utility functions for text processing
"""

def turkish_to_ascii(text):
    """
    Convert Turkish characters to ASCII equivalents for display compatibility.
    ş->s, ğ->g, ü->u, ö->o, ç->c, ı->i, İ->I
    """
    if not text:
        return text
    
    replacements = {
        'ş': 's', 'Ş': 'S',
        'ğ': 'g', 'Ğ': 'G',
        'ü': 'u', 'Ü': 'U',
        'ö': 'o', 'Ö': 'O',
        'ç': 'c', 'Ç': 'C',
        'ı': 'i', 'İ': 'I',
    }
    
    result = text
    for turkish, ascii_char in replacements.items():
        result = result.replace(turkish, ascii_char)
    
    return result







