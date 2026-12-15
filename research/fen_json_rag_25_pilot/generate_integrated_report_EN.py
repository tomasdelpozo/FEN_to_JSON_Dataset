"""Spanish pilot report, based only on saved Phoenix SQLite records."""
import argparse, json, sqlite3, sys, textwrap, statistics, os
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Preformatted, KeepTogether
from reportlab.graphics.shapes import Drawing, Rect, String, Line
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
HOME = Path.home()
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / 'tfm-ai-lab'))
from fen_validation import evaluate
ap = argparse.ArgumentParser()
ap.add_argument('--partial', action='store_true')
args = ap.parse_args()
D = json.loads((ROOT / 'pilot.json').read_text())
online = json.loads((ROOT / 'online_evaluation.json').read_text(encoding='utf8'))
for entry in online:
    entry['name'] = entry['name'].replace('versión no confirmada', 'version not confirmed').replace('(declarado)', '(reported)').replace(' medio ', ' medium ')
con = sqlite3.connect(f'file:{HOME}/fen-json-rag-20261120/results.sqlite3?mode=ro', uri=True)
rows = con.execute("select id,condition,position,state,request_json,result_json from jobs where id like 'pilot25|%' or id like 'control25|%' or id like 'extramodel|%' order by rowid").fetchall()
con.close()
data = {}
for id, c, p, s, q, r in rows:
    if s != 'completed':
        continue
    q = json.loads(q)
    r = json.loads(r)
    ev = evaluate(r.get('raw_output') or '', q['reference'])
    obj = ev.get('parsed')
    board = obj.get('board') if type(obj) == dict else None
    ref = q['reference']['board']
    dif = []
    if type(board) == dict:
        for square in sorted(set(board) | set(ref), key=lambda z: (-int(z[1]) if len(z) == 2 and z[1].isdigit() else 0, z)):
            expected = ref.get(square)
            actual = board.get(square)
            if expected != actual:
                dif.append({'casilla': square, 'esperada': expected, 'obtenida': actual, 'tipo': 'extra' if expected is None else 'missing' if actual is None else 'wrong piece'})
    fields = []
    for field in ('turn', 'castling', 'en_passant', 'halfmove_clock', 'fullmove_number'):
        actual = obj.get(field) if type(obj) == dict else None
        expected = q['reference'][field]
        if type(actual) != type(expected) or actual != expected:
            fields.append((field, expected, actual))
    group = q['condition'] if q['condition'] in ('sin_rag', 'fijos_5', 'qwen3b_sin', 'nemotron_sin') else q['k']
    data[group, p] = {'request': q, 'result': r, 'eval': ev, 'dif': dif if type(board) == dict else None, 'meta': fields}
GROUPS = ('sin_rag', 'fijos_5', 5, 10, 15, 20, 25, 'qwen3b_sin', 'nemotron_sin')
LABELS = {'sin_rag': 'No examples', 'fijos_5': 'Fixed 5', 'qwen3b_sin': 'Qwen 3B none', 'nemotron_sin': 'Nemotron none', 5: 'RAG 5', 10: 'RAG 10', 15: 'RAG 15', 20: 'RAG 20', 25: 'RAG 25'}
expected = {(k, p['id']) for k in GROUPS for p in D['positions']}
if not args.partial and set(data) != expected:
    raise SystemExit(f'Pilot incomplete: {len(data)}/{len(expected)}; final report not generated')
path = ROOT / ('PARTIAL_REVIEW_EN.pdf' if args.partial else 'RAG_Local_and_Online_Models_Report_EN.pdf')
font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
if font_path.exists():
    pdfmetrics.registerFont(TTFont('ChessDejaVu', str(font_path)))
styles = getSampleStyleSheet()
body = ParagraphStyle('bodyES', parent=styles['BodyText'], fontName='Helvetica', fontSize=9, leading=12, spaceAfter=4)
small = ParagraphStyle('smallES', parent=body, fontSize=7.3, leading=9)
mono = ParagraphStyle('monoES', fontName='Courier', fontSize=6.6, leading=8)
title = styles['Title']
story = []

def P(s, style=body):
    return Paragraph(escape(str(s)), style)

def heading(s):
    story.append(Paragraph(escape(s), styles['Heading2']))

def table(rows, widths=None):
    cells = [[P(c, small) for c in row] for row in rows]
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#dce9f2')), ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#a8b2ba')), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4)]))
    story.append(t)

def pre(text):
    lines = []
    for line in str(text).splitlines() or ['']:
        lines.extend(textwrap.wrap(line, width=105, replace_whitespace=False, drop_whitespace=False, break_long_words=True, break_on_hyphens=False) or [''])
    for start in range(0, len(lines), 60):
        story.append(Preformatted('\n'.join(lines[start:start + 60]), mono))
        story.append(Spacer(1, 2 * mm))

def piece_label(symbol):
    if not symbol:
        return '-'
    names = {'p': 'pawn', 'n': 'knight', 'b': 'bishop', 'r': 'rook', 'q': 'queen', 'k': 'king'}
    if type(symbol) != str or len(symbol) != 1 or symbol.lower() not in names:
        return str(symbol)
    return symbol + ' - ' + names[symbol.lower()] + (' white' if symbol.isupper() else ' black')

def board_diagram(expected, actual):
    d = Drawing(480, 210)
    square = 20
    symbols = {'K': '♔', 'Q': '♕', 'R': '♖', 'B': '♗', 'N': '♘', 'P': '♙', 'k': '♚', 'q': '♛', 'r': '♜', 'b': '♝', 'n': '♞', 'p': '♟'}
    for x0, title, board in ((38, 'REFERENCE BOARD', expected), (270, 'MODEL RESPONSE', actual)):
        d.add(String(x0, 192, title, fontName='Helvetica-Bold', fontSize=9, fillColor=colors.HexColor('#193b52')))
        if type(board) != dict:
            d.add(String(x0, 164, 'Board not interpretable', fontSize=9, fillColor=colors.HexColor('#8b3b30')))
            continue
        for row in range(8):
            for col in range(8):
                sq = 'abcdefgh'[col] + str(8 - row)
                x = x0 + col * square
                y = 24 + (7 - row) * square
                diff = expected.get(sq) != board.get(sq)
                base = colors.HexColor('#f1e7d3') if (row + col) % 2 == 0 else colors.HexColor('#bbcfbe')
                if diff:
                    base = colors.HexColor('#f4a99e')
                d.add(Rect(x, y, square, square, fillColor=base, strokeColor=colors.white, strokeWidth=0.2))
                piece = board.get(sq)
                if piece:
                    label = (symbols.get(piece, '?') if type(piece) == str else '?') if font_path.exists() else piece if type(piece) == str and len(piece) == 1 else '?'
                    d.add(String(x + 2, y + 3, label, fontName='ChessDejaVu' if font_path.exists() else 'Helvetica-Bold', fontSize=15, fillColor=colors.HexColor('#132d3a')))
            d.add(String(x0 - 10, 24 + (7 - row) * square + 6, str(8 - row), fontSize=6, fillColor=colors.grey))
        for col, f in enumerate('abcdefgh'):
            d.add(String(x0 + col * square + 7, 13, f, fontSize=6, fillColor=colors.grey))
    return d

def header(c, doc):
    c.setFont('Helvetica', 8)
    c.setFillColor(colors.grey)
    c.drawRightString(A4[0] - 15 * mm, 10 * mm, f'Qwen RAG pilot | {doc.page}')
story.append(Paragraph(('PARTIAL REVIEW - ' if args.partial else '') + 'RAG pilot report: FEN to JSON', title))
story.append(Spacer(1, 4 * mm))
story.append(P('Primary model: Qwen2.5-1.5B-Instruct, FP16. Five validation positions, each tested without examples, with five fixed examples, and with 5, 10, 15, 20 and 25 retrieved examples. Qwen2.5-3B and Nemotron are also evaluated without examples on the same five positions. Temperature 0; maximum 2,048 output tokens.'))
story.append(P('Descriptive report with three local models and four responses from online services supplied by the user. The local conditions are paired on the same five positions. Qwen 3B and Nemotron are tested only without examples and differ in model, size, backend and quantisation. The findings are exploratory.'))
heading('Objective and experimental design')
story.append(P('The objective is to study what happens when the number of retrieved examples shown to Qwen2.5-1.5B-Instruct for FEN-to-JSON conversion increases. Seven conditions are tested for Qwen 1.5B on the same five positions: no examples, five fixed examples, and RAG with 5, 10, 15, 20 or 25 examples. Qwen 3B and Nemotron are also evaluated without examples, for a total of 45 responses. Comparing five fixed examples with RAG 5 keeps the number of examples constant while changing how they are selected.'))
heading('Dataset and position selection')
story.append(P('Examples come exclusively from the 80,000 training rows of the FEN_to_JSON_Dataset. The five positions to convert come from the validation split: one position whose FEN en passant field is not - and one from each of the piece-count ranges 2-12, 13-20, 21-27 and 28-32. Selection is reproducible with seed 20261120 and excludes board placements identical to training examples. Dataset reference labels are deterministic; their fields and boards were checked against an independent FEN expansion.'))
story.append(P('The selection is deliberately diverse, not a representative random sample. Results are exploratory; five positions are insufficient to establish performance across the full distribution of positions.'))
heading('RAG system implementation')
story.append(P('First, the 80,000 training positions are read and their features calculated. For each validation position, all candidates are compared and identical boards excluded. Candidates are ordered by increasing distance; ties are resolved by training-set line number.'))
story.append(P('Distance = piece differences by square + 0.5 times the absolute difference in counts for each piece type and colour + 2 for each mismatch in side to move, castling rights and presence of an en passant target square. The distance is a design choice, not a validated difficulty measure. Move counters and the exact en passant square are not included in the distance.'))
story.append(P('The program calculates the 25 neighbours once for each position. The test with five uses the first five, the test with ten uses the first ten, and so on. The lists are therefore nested and maintain the order of similarity. Each example contributes its FEN and correct JSON; the FEN to be converted by Qwen is then appended. RAG does not change model weights. The no-example condition uses the same instructions without demonstrations. The fixed-five condition always uses the same five training rows, selected previously in another study and checked not to match the validation positions.'))
story.append(P(f"Shared index preparation took {D['index_seconds']:.2f} seconds. The search times for the 25 neighbours per position were: " + ', '.join((f"{p['id']}: {p['retrieval_seconds']:.2f} s" for p in D['positions'])) + '. Retrieval was performed once and reused; these times are excluded from the generation time for each response.'))
heading('Models, execution and parameters')
story.append(P('The Qwen2.5-1.5B-Instruct and Qwen2.5-3B-Instruct models use FP16 weights with Transformers and PyTorch; Nemotron 3.5 Bolt E4B uses GGUF Q4 and llama-server. The Phoenix GPU is an NVIDIA TITAN Xp with 12 GB. Differences in model, quantisation and backend limit direct causal comparison. The model chat template is used, with deterministic decoding (do_sample=False), repetition penalty 1.0 and up to 2,048 new tokens. An individual 600-second limit is applied to each generation; there is no global experiment deadline.'))
story.append(P('The configured model context limit is 32,768 tokens. Before inference, the five prompts with 25 examples were measured at between 2,222 and 6,183 tokens, excluding the response. The length of each prompt and its timing are recorded in the detailed records.'))
heading('Evaluation and traceability')
story.append(P('An independent evaluator compares the object against the deterministic reference. It records whether the entire text is valid JSON, whether it meets the exact schema and whether each field matches. It also reports a separate lenient evaluation that allows removal of a single Markdown fence without correcting the content. The detailed records show both interpretations and the complete original text.'))
story.append(P('Preparation: prepare_pilot.py and prepare_controls.py. Inference and incremental storage: run_pilot.py, run_controls.py and run_extra_models.py. Report: generate_comparison_report.py. The pilot.json and results.sqlite3 files preserve examples, positions, prompts, responses, metrics and errors. Requests are atomically reserved in the same ledger and count against the limit of 200; an interrupted request is not automatically repeated.'))
story.append(P('Dataset SHA-256 hashes: training ' + D['train_sha256'] + '; validation ' + D['validation_sha256'] + '.', small))
heading('How to read the results')
story.append(P('Strict exact: a JSON response without additional text, with a valid schema and all fields correct. Extracted: a single Markdown fence may be removed and the JSON is evaluated again without correcting its content. An incorrect square may represent a missing piece, an extra piece or a wrong piece. If the board is not an interpretable object, the number of differing squares is marked not assessable, not zero.'))
heading('Summary by number of examples')
rows = [['Condition', 'Completed', 'Strict JSON', 'Extracted schema', 'Strict exact', 'Extracted exact', 'Mean time (s)']]
for k in GROUPS:
    z = [data[k, p['id']] for p in D['positions'] if (k, p['id']) in data]
    rows.append([LABELS[k], f'{len(z)}/5', sum((x['result']['strict_json'] for x in z)), sum((x['eval']['schema_correct'] for x in z)), sum((x['result']['evaluation']['exact_match'] for x in z)), sum((x['eval']['semantic_correct'] for x in z)), f"{statistics.mean((x['result']['metrics']['seconds'] for x in z)):.1f}" if z else '-'])
table(rows, [60, 70, 70, 75, 75, 75, 68])
story.append(Spacer(1, 4 * mm))
heading('Paired comparison: RAG versus controls')
story.append(P('For the same positions, complete conversions are compared after removing a single Markdown fence. The number of incorrect squares is also compared when both boards are interpretable. Fewer incorrect squares do not guarantee that the other fields are correct.', small))
comp = [['RAG / reference', 'Complete pairs', 'Only RAG exact', 'Only control exact', 'Fewer / equal / more incorrect squares', 'Comparable boards']]
for base in ('sin_rag', 'fijos_5', 'qwen3b_sin', 'nemotron_sin'):
    for k in (5, 10, 15, 20, 25):
        pairs = [(data[k, p['id']], data[base, p['id']]) for p in D['positions'] if (k, p['id']) in data and (base, p['id']) in data]
        comparable = [(a, b) for a, b in pairs if a['dif'] is not None and b['dif'] is not None]
        comp.append([LABELS[k] + ' / ' + LABELS[base], len(pairs), sum((a['eval']['semantic_correct'] and (not b['eval']['semantic_correct']) for a, b in pairs)), sum((b['eval']['semantic_correct'] and (not a['eval']['semantic_correct']) for a, b in pairs)), f"{sum((len(a['dif']) < len(b['dif']) for a, b in comparable))} / {sum((len(a['dif']) == len(b['dif']) for a, b in comparable))} / {sum((len(a['dif']) > len(b['dif']) for a, b in comparable))}", len(comparable)])
table(comp, [115, 55, 65, 70, 115, 70])
story.append(P('Cells show counts, not percentages or statistical tests. Uninterpretable cases are excluded only from the square comparison. Compared with Qwen 3B or Nemotron, the model and backend also differ; those rows do not isolate the effect of RAG.', small))
timechart = Drawing(480, 155)
allmeans = []
for k in GROUPS:
    z = [data[k, p['id']]['result']['metrics']['seconds'] for p in D['positions'] if (k, p['id']) in data]
    allmeans.append(statistics.mean(z) if z else None)
maxmean = max([v for v in allmeans if v is not None] + [1])
timechart.add(Line(45, 25, 455, 25, strokeColor=colors.grey, strokeWidth=0.5))
for i, (k, v) in enumerate(zip(GROUPS, allmeans)):
    x = 49 + i * 45
    if v is not None:
        height = 95 * v / maxmean
        timechart.add(Rect(x, 25, 34, height, fillColor=colors.HexColor('#287a9e'), strokeColor=None))
        timechart.add(String(x + 2, 31 + height, f'{v:.1f} s', fontSize=8))
    timechart.add(String(x + 2, 11, {'sin_rag': 'None', 'fijos_5': 'F5', 'qwen3b_sin': '3B', 'nemotron_sin': 'Nem', 5: 'R5', 10: 'R10', 15: 'R15', 20: 'R20', 25: 'R25'}[k], fontSize=7))
timechart.add(String(5, 142, 'Seconds', fontSize=8))
timechart.add(String(135, 0, 'None / F = fixed / R = RAG / 3B and Nem = no examples', fontSize=8))
story.append(KeepTogether([Paragraph('Chart: mean generation time per response', styles['Heading2']), timechart]))
heading('Board error types')
errrows = [['Examples', 'Missing', 'Extra', 'Wrong piece', 'Not assessable']]
for k in GROUPS:
    z = [data[k, p['id']] for p in D['positions'] if (k, p['id']) in data]
    ds = [d for x in z if x['dif'] is not None for d in x['dif']]
    errrows.append([LABELS[k], sum((x['tipo'] == 'missing' for x in ds)), sum((x['tipo'] == 'extra' for x in ds)), sum((x['tipo'] == 'wrong piece' for x in ds)), sum((x['dif'] is None for x in z))])
table(errrows, [80, 75, 75, 110, 100])
story.append(P('The piece columns sum differing squares only in interpretable boards. Cases without an interpretable board are shown separately.', small))
draw = Drawing(480, 230)
draw.add(String(0, 212, 'Darker colour = more differing squares. Grey = response not interpretable.', fontSize=8))
xs = 145
ys = 185
size = 37
for j, p in enumerate(D['positions']):
    draw.add(String(xs + j * 58 + 3, ys + 19, p['id'].replace('PILOT_', 'P'), fontSize=8))
for i, k in enumerate(GROUPS):
    y = ys - i * 20
    draw.add(String(18, y + 4, LABELS[k], fontSize=8))
    for j, p in enumerate(D['positions']):
        d = data.get((k, p['id']))
        n = len(d['dif']) if d and d['dif'] is not None else None
        color = colors.HexColor('#e8eaed') if n is None else colors.Color(1, max(0.18, 1 - min(n, 30) / 40), max(0.18, 1 - min(n, 30) / 40))
        draw.add(Rect(xs + j * 58, y, size, 16, fillColor=color, strokeColor=colors.grey, strokeWidth=0.3))
        draw.add(String(xs + j * 58 + 12, y + 4, str(n) if n is not None else '-', fontSize=8))
story.append(KeepTogether([Paragraph('Chart: incorrect squares by position and example count', styles['Heading2']), draw]))
story.append(P('A differing square does not necessarily mean one wrong piece: a misplaced piece can produce one missing square and one extra square.', small))
heading('Design and limitations')
story.append(P('The five positions were selected from validation to explore difficulties without using the test split in this pilot. The no-example and fixed-five controls enable paired comparisons. Each example list comes only from training, excludes identical boards and is ordered by structural distance; larger configurations include the smaller ones. Examples are deterministic labels, not invented responses. This is a small, selected sample: it cannot support generalisation or causal attribution to RAG.'))
story.append(P('The SQLite records and pilot.json are preserved separately with prompts, responses, times, references, identifiers and distances. Markdown-fence extraction is used only as an additional metric, without changing the strict result.'))
story.append(PageBreak())
heading('Online models: 20-position benchmark')
story.append(P('These responses were manually supplied by the user for the 20 positions FEN_001 to FEN_020 in the online benchmark. Model labels and settings are those reported by the user; the exact version serving each session and whether external tools were active were not independently verified. No additional calls were made and online generation times were not measured.'))
story.append(P('Comparability: local models were evaluated on five validation positions in individual requests; online services answered 20 test positions in a batch. The sets, sample sizes and protocols differ. Their percentages describe separate results and must not be interpreted as a paired comparison or a causal ranking of models.'))
heading('Results on the same 20 online positions')
online_rows = [['Service and reported model', 'Responses', 'Schema', 'Correct board', 'Full object correct', 'Text handling']]
for o in online:
    z = o['summary']
    label = 'Pasted text normalised' if o['transforms'] else 'Valid JSON as received'
    online_rows.append([o['name'], f"{z['received']}/20", f"{z['schema']}/20", f"{z['board']}/20", f"{z['exact']}/20", label])
table(online_rows, [160, 52, 52, 65, 85, 84])
story.append(P('The figures evaluate the content of the 20 objects. In the ChatGPT transcription, the pasted text contained backslashes at line ends and HTML entities; only those artefacts were removed in an analysis copy. The received text is preserved. It is not possible to determine from this transcription whether the original response was strict JSON.', small))
onchart = Drawing(480, 135)
onchart.add(String(5, 120, 'Fully correct conversions (maximum 20)', fontSize=9))
for i, o in enumerate(online):
    y = 88 - i * 24
    n = o['summary']['exact']
    onchart.add(String(5, y + 4, {'deepseek': 'DeepSeek', 'chatgpt': 'ChatGPT', 'gemini': 'Gemini', 'claude': 'Claude'}[o['key']], fontSize=9))
    onchart.add(Rect(105, y, 300 * n / 20, 16, fillColor=colors.HexColor('#287a9e'), strokeColor=None))
    onchart.add(String(110 + 300 * n / 20, y + 4, f'{n}/20', fontSize=9))
story.append(onchart)
heading('Model versions and official sources')
story.append(P('DeepSeek: the exact version used for the response is not recorded. Official documentation states that on 17 October 2026 the web and app were updated to DeepSeek-V4.1-Flash-1017; this alone does not establish which variant served this response. Source: https://api-docs.deepseek.com/updates/'))
story.append(P('ChatGPT GPT-6 Instant, Gemini 4 Hydrogen and Claude Sonnet 5.5 medium: model names or settings reported by the user, without a technical session identifier. Official availability sources: https://help.openai.com/en/articles/20001354-gpt-6-and-other-models-in-chatgpt ; https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-hydrogen/ ; https://www.anthropic.com/claude/sonnet .', small))
story.append(P('Online labels do not certify model sizes or allow cost or latency measurement. Results come from responses supplied in conversation and have not been reproduced through an API.'))
story.append(PageBreak())
heading('Detailed records: local tests')
for k in GROUPS:
    for pos in D['positions']:
        x = data.get((k, pos['id']))
        if x is None:
            continue
        q = x['request']
        r = x['result']
        ev = x['eval']
        story.append(Paragraph(f"{pos['id']} - {LABELS[k]}", styles['Heading2']))
        story.append(P(f"Model: {q['model']['name']} | source: {q['validation_id']} | pieces: {q['pieces']} | time: {r['metrics']['seconds']:.1f} s | input tokens: {r['metrics']['input_tokens']}"))
        story.append(P('Repository: ' + q['model']['repo'] + ' | backend: ' + q['model']['backend'] + ' | quantisation: ' + q['model']['quant'] + ' | cached revision: ' + str(q.get('model_revision') or 'see manifest_v2.json'), small))
        story.append(P('FEN: ' + q['fen']))
        story.append(P('Training examples (in order): ' + (', '.join(q['retrieved_example_ids']) if q['retrieved_example_ids'] else 'none'), small))
        story.append(P(f"Strict JSON: {('yes' if r['strict_json'] else 'no')} | schema after extraction: {('yes' if ev['schema_correct'] else 'no')} | exact after extraction: {('yes' if ev['semantic_correct'] else 'no')} | possible output/time limit: {('yes' if r['metrics']['time_or_output_limit_possible'] else 'no')}"))
        heading('Result for each component')
        obj = ev.get('parsed')
        board = obj.get('board') if type(obj) == dict else None
        component_rows = [['Component', 'Result', 'Expected', 'Received']]
        board_status = 'NOT ASSESSABLE' if type(board) != dict else 'CORRECT' if board == q['reference']['board'] else 'INCORRECT'
        component_rows.append(['board (pieces)', board_status, f"{len(q['reference']['board'])} pieces", f'{len(board)} entries' if type(board) == dict else 'Not an object'])
        for field in ('turn', 'castling', 'en_passant', 'halfmove_clock', 'fullmove_number'):
            wanted = q['reference'][field]
            if type(obj) != dict:
                component_rows.append([field, 'NOT ASSESSABLE', repr(wanted), 'No JSON object'])
            elif field not in obj:
                component_rows.append([field, 'MISSING', repr(wanted), '-'])
            else:
                actual = obj[field]
                ok = type(actual) == type(wanted) and actual == wanted
                component_rows.append([field, 'CORRECT' if ok else 'INCORRECT', repr(wanted), repr(actual)])
        table(component_rows, [140, 100, 100, 100])
        heading('Visual board comparison')
        story.append(P('Red squares differ; an empty red square on the model board indicates a missing piece.', small))
        story.append(board_diagram(q['reference']['board'], board))
        heading('Piece differences')
        if x['dif'] is None:
            story.append(P('Not assessable: no interpretable board object could be obtained.'))
        elif not x['dif']:
            story.append(P('None: all squares match.'))
        else:
            story.append(P(f"{len(x['dif'])} differing squares. '-' indicates no piece."))
            table([['Square', 'Expected', 'Received', 'Type']] + [[v['casilla'], piece_label(v['esperada']), piece_label(v['obtenida']), v['tipo']] for v in x['dif']], [50, 125, 125, 100])
        heading('Differences in other fields')
        if not x['meta']:
            story.append(P('None.'))
        else:
            table([['Field', 'Expected', 'Received']] + [[f, repr(a), repr(b)] for f, a, b in x['meta']], [150, 115, 115])
        heading('Complete model response (original text)')
        pre(r.get('raw_output') or '[Empty response]')
        if r.get('reasoning_content'):
            heading('Reasoning content separated by the server')
            pre(r['reasoning_content'])
        heading('Correct reference JSON')
        pre(json.dumps(q['reference'], indent=2, ensure_ascii=False))
        story.append(PageBreak())
if story and isinstance(story[-1], PageBreak):
    story.pop()
story.append(PageBreak())
heading('Detailed records: online responses')
for o in online:
    for item in o['positions']:
        obj = item['response']
        ref = item['reference']
        board = obj.get('board') if type(obj) == dict else None
        story.append(Paragraph(o['name'] + ' - ' + item['id'], styles['Heading2']))
        story.append(P('FEN: ' + item['fen']))
        story.append(P('Source: response supplied by the user. Model and version reported by the user, not independently verified. ' + ('Transcription normalised for parsing.' if o['transforms'] else 'Supplied text parseable as strict JSON.')))
        story.append(P(f"Schema: {('correct' if item['schema_valid'] else 'incorrect')} | full object: {('correct' if item['exact_match'] else 'incorrect')} | board: {('correct' if item['board_match'] else 'incorrect')}"))
        component = [['Component', 'Result', 'Expected', 'Received']]
        state = 'NOT ASSESSABLE' if type(board) != dict else 'CORRECT' if item['board_match'] else 'INCORRECT'
        component.append(['board (pieces)', state, str(len(ref['board'])) + ' pieces', str(len(board)) + ' entries' if type(board) == dict else 'Not an object'])
        for field in ('turn', 'castling', 'en_passant', 'halfmove_clock', 'fullmove_number'):
            wanted = ref[field]
            if type(obj) != dict:
                component.append([field, 'NOT ASSESSABLE', repr(wanted), 'No JSON object'])
            elif field not in obj:
                component.append([field, 'MISSING', repr(wanted), '-'])
            else:
                actual = obj[field]
                ok = type(actual) == type(wanted) and actual == wanted
                component.append([field, 'CORRECT' if ok else 'INCORRECT', repr(wanted), repr(actual)])
        table(component, [140, 100, 100, 100])
        heading('Visual board comparison')
        story.append(board_diagram(ref['board'], board))
        heading('Piece differences')
        if type(board) != dict:
            story.append(P('Not assessable: board not interpretable.'))
        else:
            dif = []
            for square in sorted(set(board) | set(ref['board']), key=lambda z: (-int(z[1]) if len(z) == 2 and z[1].isdigit() else 0, z)):
                a = ref['board'].get(square)
                b = board.get(square)
                if a != b:
                    dif.append([square, piece_label(a), piece_label(b), 'extra' if a is None else 'missing' if b is None else 'wrong piece'])
            if dif:
                table([['Square', 'Expected', 'Received', 'Type']] + dif, [50, 125, 125, 100])
            else:
                story.append(P('None: all squares match.'))
        heading('JSON object received for this position')
        pre(json.dumps(obj, indent=2, ensure_ascii=False) if obj is not None else '[No response]')
        heading('Correct reference JSON')
        pre(json.dumps(ref, indent=2, ensure_ascii=False))
        story.append(PageBreak())
if story and isinstance(story[-1], PageBreak):
    story.pop()
SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm, bottomMargin=15 * mm, title='RAG pilot report: FEN to JSON').build(story, onFirstPage=header, onLaterPages=header)
if path.stat().st_size < 1000:
    raise RuntimeError('PDF unexpectedly small')
print('PDF', path, 'pruebas', len(data), 'bytes', path.stat().st_size, flush=True)
