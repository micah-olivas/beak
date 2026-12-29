"""Non-canonical residues beak accepts in imported variants.

Add a residue with one line. Codes are part of each sequence's ID, so never
change or reuse one; names and other spellings can be edited freely. Matching
ignores case.
"""

# code: (name, other accepted spellings)
NONCANONICAL = {
    'AHA': ('azidohomoalanine', ()),
    'BPA': ('p-benzoylphenylalanine', ('pBpa',)),
}
