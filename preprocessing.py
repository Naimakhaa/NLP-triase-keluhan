import re

slang_dict = {
    'yg': 'yang', 'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak',
    'tdk': 'tidak', 'bgt': 'banget', 'bngt': 'banget', 'dg': 'dengan', 'dgn': 'dengan',
    'sdh': 'sudah', 'udh': 'sudah', 'blm': 'belum', 'lom': 'belum', 'krn': 'karena', 'karna': 'karena',
    'tp': 'tapi', 'tpi': 'tapi', 'klo': 'kalau', 'kl': 'kalau', 'kalo': 'kalau',
    'sy': 'saya', 'aku': 'saya', 'ak': 'saya', 'gw': 'saya', 'gue': 'saya',
    'lu': 'kamu', 'lo': 'kamu', 'km': 'kamu', 'kak': 'kakak', 'min': 'admin',
    'apk': 'aplikasi', 'app': 'aplikasi', 'eror': 'error', 'lemot': 'lambat', 'lelet': 'lambat',
    'bener': 'benar', 'beneran': 'benaran', 'brg': 'barang', 'pkt': 'paket',
    'ongkir': 'ongkos kirim', 'tf': 'transfer', 'co': 'checkout', 'cod': 'bayar di tempat',
    'splater': 'spaylater', 'paylater': 'spaylater', 'sm': 'sama', 'utk': 'untuk',
    'buat': 'untuk', 'dr': 'dari', 'dlm': 'dalam', 'pdhl': 'padahal', 'skrg': 'sekarang',
    'skarang': 'sekarang', 'lg': 'lagi', 'jd': 'jadi', 'jdi': 'jadi', 'org': 'orang',
    'bnyak': 'banyak', 'byk': 'banyak', 'hrs': 'harus', 'hrus': 'harus', 'bs': 'bisa',
    'bsa': 'bisa', 'gmana': 'bagaimana', 'gimana': 'bagaimana', 'knp': 'kenapa', 'knpa': 'kenapa',
    'aj': 'saja', 'aja': 'saja', 'doang': 'saja', 'trus': 'terus', 'trs': 'terus',
    'nyampe': 'sampai', 'sampe': 'sampai', 'batalin': 'batalkan', 'balikin': 'kembalikan',
    'retur': 'pengembalian', 'refund': 'pengembalian dana'
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)        # Hapus URL
    text = re.sub(r'[^a-z0-9\s]', ' ', text)          # Hapus simbol & emoji
    text = re.sub(r'(.)\1{2,}', r'\1', text)          # Normalisasi huruf berulang
    tokens = [slang_dict.get(t, t) for t in text.split()]
    return ' '.join(tokens)
