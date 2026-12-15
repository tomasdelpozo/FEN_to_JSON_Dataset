"""Spanish pilot report, based only on saved Phoenix SQLite records."""
import argparse,json,sqlite3,sys,textwrap,statistics,os
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Preformatted,KeepTogether
from reportlab.graphics.shapes import Drawing,Rect,String,Line
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
HOME=Path.home();ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(HOME/'tfm-ai-lab'))
from fen_validation import evaluate
ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
D=json.loads((ROOT/'pilot.json').read_text());online=json.loads((ROOT/'online_evaluation.json').read_text(encoding='utf8'));con=sqlite3.connect(f'file:{HOME}/fen-json-rag-20261120/results.sqlite3?mode=ro',uri=True)
rows=con.execute("select id,condition,position,state,request_json,result_json from jobs where id like 'pilot25|%' or id like 'control25|%' or id like 'extramodel|%' order by rowid").fetchall();con.close();data={}
for id,c,p,s,q,r in rows:
 if s!='completed':continue
 q=json.loads(q);r=json.loads(r);ev=evaluate(r.get('raw_output') or '',q['reference']);obj=ev.get('parsed');board=obj.get('board') if type(obj)==dict else None;ref=q['reference']['board'];dif=[]
 if type(board)==dict:
  for square in sorted(set(board)|set(ref),key=lambda z:(-int(z[1]) if len(z)==2 and z[1].isdigit() else 0,z)):
   expected=ref.get(square);actual=board.get(square)
   if expected!=actual:dif.append({'casilla':square,'esperada':expected,'obtenida':actual,'tipo':'extra' if expected is None else ('ausente' if actual is None else 'pieza incorrecta')})
 fields=[]
 for field in ('turn','castling','en_passant','halfmove_clock','fullmove_number'):
  actual=obj.get(field) if type(obj)==dict else None;expected=q['reference'][field]
  if type(actual)!=type(expected) or actual!=expected:fields.append((field,expected,actual))
 group=q['condition'] if q['condition'] in ('sin_rag','fijos_5','qwen3b_sin','nemotron_sin') else q['k'];data[(group,p)]={'request':q,'result':r,'eval':ev,'dif':dif if type(board)==dict else None,'meta':fields}
GROUPS=('sin_rag','fijos_5',5,10,15,20,25,'qwen3b_sin','nemotron_sin')
LABELS={'sin_rag':'Sin ejemplos','fijos_5':'Fijos 5','qwen3b_sin':'Qwen 3B sin','nemotron_sin':'Nemotron sin',5:'RAG 5',10:'RAG 10',15:'RAG 15',20:'RAG 20',25:'RAG 25'}
expected={(k,p['id']) for k in GROUPS for p in D['positions']}
if not args.partial and set(data)!=expected:raise SystemExit(f'Pilot incomplete: {len(data)}/{len(expected)}; final report not generated')
path=ROOT/('REVISION_PARCIAL_INTEGRADA.pdf' if args.partial else 'Memoria_RAG_comparacion_locales_online.pdf')
font_path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
if font_path.exists():pdfmetrics.registerFont(TTFont('ChessDejaVu',str(font_path)))
styles=getSampleStyleSheet(); body=ParagraphStyle('bodyES',parent=styles['BodyText'],fontName='Helvetica',fontSize=9,leading=12,spaceAfter=4);small=ParagraphStyle('smallES',parent=body,fontSize=7.3,leading=9);mono=ParagraphStyle('monoES',fontName='Courier',fontSize=6.6,leading=8);title=styles['Title']; story=[]
def P(s,style=body):return Paragraph(escape(str(s)),style)
def heading(s):story.append(Paragraph(escape(s),styles['Heading2']))
def table(rows,widths=None):
 cells=[[P(c,small) for c in row] for row in rows];t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce9f2')),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#a8b2ba')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4)]));story.append(t)
def pre(text):
 lines=[]
 for line in str(text).splitlines() or ['']:
  lines.extend(textwrap.wrap(line,width=105,replace_whitespace=False,drop_whitespace=False,break_long_words=True,break_on_hyphens=False) or [''])
 for start in range(0,len(lines),60):story.append(Preformatted('\n'.join(lines[start:start+60]),mono));story.append(Spacer(1,2*mm))
def piece_label(symbol):
 if not symbol:return '-'
 names={'p':'peón','n':'caballo','b':'alfil','r':'torre','q':'dama','k':'rey'}
 if type(symbol)!=str or len(symbol)!=1 or symbol.lower() not in names:return str(symbol)
 return symbol+' - '+names[symbol.lower()]+(' blanco' if symbol.isupper() else ' negro')
def board_diagram(expected,actual):
 d=Drawing(480,210);square=20;symbols={'K':'♔','Q':'♕','R':'♖','B':'♗','N':'♘','P':'♙','k':'♚','q':'♛','r':'♜','b':'♝','n':'♞','p':'♟'}
 for x0,title,board in ((38,'TABLERO CORRECTO',expected),(270,'RESPUESTA DEL MODELO',actual)):
  d.add(String(x0,192,title,fontName='Helvetica-Bold',fontSize=9,fillColor=colors.HexColor('#193b52')))
  if type(board)!=dict:
   d.add(String(x0,164,'Tablero no interpretable',fontSize=9,fillColor=colors.HexColor('#8b3b30')));continue
  for row in range(8):
   for col in range(8):
    sq='abcdefgh'[col]+str(8-row);x=x0+col*square;y=24+(7-row)*square
    diff=expected.get(sq)!=board.get(sq);base=colors.HexColor('#f1e7d3') if (row+col)%2==0 else colors.HexColor('#bbcfbe')
    if diff:base=colors.HexColor('#f4a99e')
    d.add(Rect(x,y,square,square,fillColor=base,strokeColor=colors.white,strokeWidth=.2))
    piece=board.get(sq)
    if piece:
     label=(symbols.get(piece,'?') if type(piece)==str else '?') if font_path.exists() else (piece if type(piece)==str and len(piece)==1 else '?')
     d.add(String(x+2,y+3,label,fontName='ChessDejaVu' if font_path.exists() else 'Helvetica-Bold',fontSize=15,fillColor=colors.HexColor('#132d3a')))
   d.add(String(x0-10,24+(7-row)*square+6,str(8-row),fontSize=6,fillColor=colors.grey))
  for col,f in enumerate('abcdefgh'):d.add(String(x0+col*square+7,13,f,fontSize=6,fillColor=colors.grey))
 return d
def header(c,doc):
 c.setFont('Helvetica',8);c.setFillColor(colors.grey);c.drawRightString(A4[0]-15*mm,10*mm,f'Piloto RAG Qwen | {doc.page}')
story.append(Paragraph(('REVISION PARCIAL - ' if args.partial else '')+'Memoria del piloto RAG: FEN a JSON',title));story.append(Spacer(1,4*mm));story.append(P('Modelo principal: Qwen2.5-1.5B-Instruct, FP16. Cinco posiciones de validación, cada una probada sin ejemplos, con 5 ejemplos fijos y con 5, 10, 15, 20 y 25 ejemplos recuperados. También se evalúan Qwen2.5-3B y Nemotron sin ejemplos en las mismas cinco posiciones. Temperatura 0; maximo 2048 tokens de salida.'))
story.append(P('Informe descriptivo con tres modelos locales y cuatro respuestas de servicios online facilitadas por el usuario. Las condiciones están emparejadas sobre las mismas cinco posiciones. Qwen 3B y Nemotron se prueban solo sin ejemplos, y difieren en modelo, tamaño, backend y cuantización. Las conclusiones son exploratorias.'))
heading('Objetivo y diseño experimental')
story.append(P('El objetivo es estudiar qué ocurre al aumentar el número de ejemplos recuperados que se muestran a Qwen2.5-1.5B-Instruct para convertir FEN a JSON. Se prueban siete condiciones para Qwen 1.5B sobre las mismas cinco posiciones: sin ejemplos, cinco ejemplos fijos y RAG con 5, 10, 15, 20 o 25 ejemplos; además, Qwen 3B y Nemotron se evalúan sin ejemplos, para un total de 45 respuestas. Comparar los cinco ejemplos fijos con RAG 5 mantiene constante la cantidad y cambia el criterio de selección.'))
heading('Datos y selección de posiciones')
story.append(P('Los ejemplos proceden exclusivamente de las 80.000 filas de entrenamiento del dataset FEN_to_JSON_Dataset. Las cinco posiciones a convertir proceden de validación: una posición cuyo campo FEN de captura al paso es distinto de - y una de cada intervalo de 2-12, 13-20, 21-27 y 28-32 piezas. La selección es reproducible con la semilla 20261120 y excluye tableros idénticos presentes en entrenamiento. Las etiquetas de referencia del dataset son deterministas; se verificaron sus campos y tablero frente a una expansión independiente del FEN.'))
story.append(P('La selección es deliberadamente variada, no una muestra aleatoria representativa. Los resultados son exploratorios; cinco posiciones no bastan para afirmar qué ocurrirá en toda la distribución de posiciones.'))
heading('Implementación del sistema RAG')
story.append(P('Primero se leen las 80.000 posiciones de entrenamiento y se calculan sus características. Para cada posición de validación se comparan todas las candidatas y se excluyen tableros idénticos. Las candidatas se ordenan de menor a mayor distancia; los empates se resuelven por número de línea del conjunto de entrenamiento.'))
story.append(P('Distancia = diferencias de pieza por casilla + 0,5 × diferencia absoluta en los conteos de cada tipo y color de pieza + 2 por cada discrepancia en turno, derechos de enroque y presencia de casilla de captura al paso. La distancia es una decisión de diseño, no una medida validada de dificultad. Los contadores de jugadas y la casilla exacta de captura al paso no forman parte de la distancia.'))
story.append(P('El programa calcula los 25 vecinos una sola vez para cada posición. La prueba con 5 utiliza los cinco primeros; la de 10, los diez primeros, y así sucesivamente. Por tanto, las listas son anidadas y mantienen el orden de cercanía. Cada ejemplo aporta su FEN y JSON correcto; después se añade el FEN que Qwen debe convertir. El RAG no cambia los pesos del modelo. La condición sin ejemplos usa las mismas instrucciones sin demostraciones. La condición de cinco ejemplos fijos usa siempre las mismas cinco filas del entrenamiento, seleccionadas previamente en otro estudio y verificadas para no coincidir con las posiciones de validación.'))
story.append(P(f"La preparación compartida del índice tardó {D['index_seconds']:.2f} segundos. Los tiempos de búsqueda de los 25 vecinos por posición fueron: "+', '.join(f"{p['id']}: {p['retrieval_seconds']:.2f} s" for p in D['positions'])+'. La recuperación se hizo una vez y se reutilizó; estos tiempos no están incluidos en el tiempo de generación de cada respuesta.'))
heading('Modelo, ejecución y parámetros')
story.append(P('Los modelos Qwen2.5-1.5B-Instruct y Qwen2.5-3B-Instruct usan pesos FP16 con Transformers y PyTorch; Nemotron 3.5 Bolt E4B usa GGUF Q4 y llama-server. La GPU de Phoenix es una NVIDIA TITAN Xp de 12 GB. Las diferencias de modelo, cuantización y backend limitan una comparación causal directa. Se utiliza su plantilla de chat, decodificación determinista con do_sample=False, penalización de repetición 1,0 y hasta 2048 tokens nuevos. Se aplica un límite individual de 600 segundos a cada generación; no existe un plazo global de experimento.'))
story.append(P('El contexto máximo configurado por el modelo es de 32.768 tokens. Antes de inferir se midieron los cinco prompts con 25 ejemplos, que ocuparon entre 2.222 y 6.183 tokens, sin contar la respuesta. La longitud concreta de cada prompt y los tiempos se recogen en las fichas.'))
heading('Evaluación y trazabilidad')
story.append(P('Un evaluador independiente contrasta el objeto con la referencia determinista. Registra si el texto completo es JSON válido, si cumple el esquema exacto y si cada campo coincide. Además informa por separado de una evaluación permisiva que admite quitar un único bloque Markdown sin corregir el contenido. Las fichas muestran ambas interpretaciones y el texto original íntegro.'))
story.append(P('Preparación: prepare_pilot.py y prepare_controls.py. Inferencia y guardado incremental: run_pilot.py, run_controls.py y run_extra_models.py. Memoria: generate_comparison_report.py. Los archivos pilot.json y results.sqlite3 preservan ejemplos, posiciones, prompts, resultados, métricas y errores. Las solicitudes se reservan de forma atómica en el mismo registro y cuentan frente al límite de 200; una solicitud interrumpida no se repite automáticamente.'))
story.append(P('Huellas SHA-256 del dataset: entrenamiento '+D['train_sha256']+'; validación '+D['validation_sha256']+'.',small))
heading('Cómo leer los resultados')
story.append(P('Exacta estricta: respuesta JSON sin texto adicional, esquema valido y todos los campos correctos. Extraida: se acepta retirar un unico bloque Markdown y se vuelve a evaluar el JSON sin corregir su contenido. Una casilla incorrecta puede representar una pieza ausente, una pieza de mas o una pieza equivocada. Si el tablero no es un objeto interpretable, el numero de casillas se indica como no evaluable, no como cero.'))
heading('Resumen por numero de ejemplos')
rows=[['Condición','Completadas','JSON estricto','Esquema extraido','Exactas estrictas','Exactas extraidas','Tiempo medio (s)']]
for k in GROUPS:
 z=[data[(k,p['id'])] for p in D['positions'] if (k,p['id']) in data];rows.append([LABELS[k],f'{len(z)}/5',sum(x['result']['strict_json'] for x in z),sum(x['eval']['schema_correct'] for x in z),sum(x['result']['evaluation']['exact_match'] for x in z),sum(x['eval']['semantic_correct'] for x in z),f"{statistics.mean(x['result']['metrics']['seconds'] for x in z):.1f}" if z else '-'])
table(rows,[60,70,70,75,75,75,68]);story.append(Spacer(1,4*mm))
heading('Comparación emparejada: RAG frente a los controles')
story.append(P('Para las mismas posiciones, se comparan las conversiones completas tras retirar un único bloque Markdown. También se compara el número de casillas erróneas cuando ambos tableros son interpretables. Un menor número de casillas no garantiza que los demás campos sean correctos.',small))
comp=[['RAG / referencia','Pares completos','Solo RAG exacto','Solo control exacto','Menos / igual / más casillas erróneas','Tableros comparables']]
for base in ('sin_rag','fijos_5','qwen3b_sin','nemotron_sin'):
 for k in (5,10,15,20,25):
  pairs=[(data[(k,p['id'])],data[(base,p['id'])]) for p in D['positions'] if (k,p['id']) in data and (base,p['id']) in data]
  comparable=[(a,b) for a,b in pairs if a['dif'] is not None and b['dif'] is not None]
  comp.append([LABELS[k]+' / '+LABELS[base],len(pairs),sum(a['eval']['semantic_correct'] and not b['eval']['semantic_correct'] for a,b in pairs),sum(b['eval']['semantic_correct'] and not a['eval']['semantic_correct'] for a,b in pairs),f"{sum(len(a['dif'])<len(b['dif']) for a,b in comparable)} / {sum(len(a['dif'])==len(b['dif']) for a,b in comparable)} / {sum(len(a['dif'])>len(b['dif']) for a,b in comparable)}",len(comparable)])
table(comp,[115,55,65,70,115,70]);story.append(P('Las celdas muestran conteos, no porcentajes ni pruebas estadísticas. Los casos no interpretables se excluyen solo de la comparación de casillas. Frente a Qwen 3B o Nemotron también cambian modelo y backend; esas filas no aíslan el efecto de RAG.',small))
timechart=Drawing(480,155); allmeans=[]
for k in GROUPS:
 z=[data[(k,p['id'])]['result']['metrics']['seconds'] for p in D['positions'] if (k,p['id']) in data];allmeans.append(statistics.mean(z) if z else None)
maxmean=max([v for v in allmeans if v is not None]+[1]);timechart.add(Line(45,25,455,25,strokeColor=colors.grey,strokeWidth=.5))
for i,(k,v) in enumerate(zip(GROUPS,allmeans)):
 x=49+i*45
 if v is not None:
  height=95*v/maxmean;timechart.add(Rect(x,25,34,height,fillColor=colors.HexColor('#287a9e'),strokeColor=None));timechart.add(String(x+2,31+height,f'{v:.1f} s',fontSize=8))
 timechart.add(String(x+2,11,{'sin_rag':'Sin','fijos_5':'F5','qwen3b_sin':'3B','nemotron_sin':'Nem',5:'R5',10:'R10',15:'R15',20:'R20',25:'R25'}[k],fontSize=7))
timechart.add(String(5,142,'Segundos',fontSize=8));timechart.add(String(135,0,'Sin / F = fijos / R = RAG / 3B y Nem = sin ejemplos',fontSize=8));story.append(KeepTogether([Paragraph('Gráfico: tiempo medio de generación por respuesta',styles['Heading2']),timechart]))
heading('Tipos de error de tablero')
errrows=[['Ejemplos','Faltan','Sobran','Pieza distinta','No evaluable']]
for k in GROUPS:
 z=[data[(k,p['id'])] for p in D['positions'] if (k,p['id']) in data];ds=[d for x in z if x['dif'] is not None for d in x['dif']];errrows.append([LABELS[k],sum(x['tipo']=='ausente' for x in ds),sum(x['tipo']=='extra' for x in ds),sum(x['tipo']=='pieza incorrecta' for x in ds),sum(x['dif'] is None for x in z)])
table(errrows,[80,75,75,110,100]);story.append(P('Las columnas de piezas suman casillas diferentes solo en tableros interpretables. Los casos sin tablero interpretable se indican aparte.',small))
draw=Drawing(480,230); draw.add(String(0,212,'Color mas oscuro = mas casillas distintas. Gris = respuesta no interpretable.',fontSize=8));xs=145;ys=185;size=37
for j,p in enumerate(D['positions']):draw.add(String(xs+j*58+3,ys+19,p['id'].replace('PILOT_','P'),fontSize=8))
for i,k in enumerate(GROUPS):
 y=ys-i*20;draw.add(String(18,y+4,LABELS[k],fontSize=8))
 for j,p in enumerate(D['positions']):
  d=data.get((k,p['id']));n=len(d['dif']) if d and d['dif'] is not None else None;color=colors.HexColor('#e8eaed') if n is None else colors.Color(1,max(.18,1-min(n,30)/40),max(.18,1-min(n,30)/40));draw.add(Rect(xs+j*58,y,size,16,fillColor=color,strokeColor=colors.grey,strokeWidth=.3));draw.add(String(xs+j*58+12,y+4,str(n) if n is not None else '-',fontSize=8))
story.append(KeepTogether([Paragraph('Gráfico: casillas incorrectas por posición y ejemplos',styles['Heading2']),draw]));story.append(P('Una casilla distinta no indica necesariamente una pieza equivocada: una pieza desplazada puede producir una casilla ausente y otra extra.',small))
heading('Diseno y limites')
story.append(P('Las cinco posiciones se eligieron de validacion para explorar dificultades y no utilizar el conjunto de test en este piloto. Los controles sin ejemplos y con cinco ejemplos fijos permiten comparaciones emparejadas. Cada lista de ejemplos procede solo de entrenamiento, excluye tableros identicos y esta ordenada por distancia estructural; las configuraciones mas grandes incluyen las menores. Los ejemplos son etiquetas deterministas, no respuestas inventadas. Es una muestra pequena y seleccionada: no permite generalizar resultados ni atribuir causalidad a RAG.'))
story.append(P('Se conservan por separado los registros SQLite y pilot.json con los prompts, respuestas, tiempos, referencias, identificadores y distancias. La extraccion del bloque Markdown solo se utiliza como metrica adicional, sin modificar el resultado estricto.'))
story.append(PageBreak());heading('Modelos online: benchmark de 20 posiciones')
story.append(P('Estas respuestas fueron facilitadas manualmente por el usuario para las 20 posiciones FEN_001 a FEN_020 del benchmark online. Las etiquetas de los modelos y ajustes son los comunicados por el usuario; no se ha verificado de forma independiente qué versión atendió cada sesión ni si había herramientas externas activas. No se hicieron llamadas adicionales ni se midieron tiempos de generación online.'))
story.append(P('Comparabilidad: los modelos locales se evaluaron en cinco posiciones de validación y en solicitudes individuales; los online respondieron a 20 posiciones de test en un lote. Son conjuntos, tamaños de muestra y protocolos distintos. Sus porcentajes describen resultados separados y no deben interpretarse como una comparación emparejada o una clasificación causal entre modelos.'))
heading('Resultados sobre las mismas 20 posiciones online')
online_rows=[['Servicio y nombre declarado','Respuestas','Esquema','Tablero correcto','Objeto completo correcto','Tratamiento del texto']]
for o in online:
 z=o['summary'];label='Normalización de pegado' if o['transforms'] else 'JSON recibido válido';online_rows.append([o['name'],f"{z['received']}/20",f"{z['schema']}/20",f"{z['board']}/20",f"{z['exact']}/20",label])
table(online_rows,[160,52,52,65,85,84])
story.append(P('Las cifras evalúan el contenido de los 20 objetos. En ChatGPT, el texto pegado incorporaba barras al final de línea y entidades HTML; se eliminaron exclusivamente esos artefactos en una copia de análisis. Se preserva el texto recibido. No es posible determinar a partir de esa transcripción si la respuesta original era JSON estricto.',small))
onchart=Drawing(480,135);onchart.add(String(5,120,'Conversiones completas correctas (máximo 20)',fontSize=9))
for i,o in enumerate(online):
 y=88-i*24;n=o['summary']['exact'];onchart.add(String(5,y+4,{'deepseek':'DeepSeek','chatgpt':'ChatGPT','gemini':'Gemini','claude':'Claude'}[o['key']],fontSize=9));onchart.add(Rect(105,y,300*n/20,16,fillColor=colors.HexColor('#287a9e'),strokeColor=None));onchart.add(String(110+300*n/20,y+4,f'{n}/20',fontSize=9))
story.append(onchart)
heading('Versiones y fuentes oficiales')
story.append(P('DeepSeek: la versión exacta de la respuesta no consta. La documentación oficial indica que el 17-10-2026 se actualizó la web y la aplicación a DeepSeek-V4.1-Flash-1017; esto no demuestra por sí solo qué variante atendió esta respuesta. Fuente: https://api-docs.deepseek.com/updates/'))
story.append(P('ChatGPT GPT-6 Instant, Gemini 4 Hydrogen y Claude Sonnet 5.5 medio: nombres o ajustes declarados por el usuario, sin identificador técnico de la sesión. Fuentes oficiales sobre disponibilidad: https://help.openai.com/en/articles/20001354-gpt-6-and-other-models-in-chatgpt ; https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-hydrogen/ ; https://www.anthropic.com/claude/sonnet .',small))
story.append(P('Las etiquetas online no certifican tamaños de modelo ni permiten medir coste o latencia. Los resultados proceden de respuestas aportadas en conversación y no han sido reproducidos mediante API.'))
story.append(PageBreak());heading('Fichas detalladas: pruebas locales')
for k in GROUPS:
 for pos in D['positions']:
  x=data.get((k,pos['id']))
  if x is None:continue
  q=x['request'];r=x['result'];ev=x['eval'];story.append(Paragraph(f"{pos['id']} - {LABELS[k]}",styles['Heading2']))
  story.append(P(f"Modelo: {q['model']['name']} | origen: {q['validation_id']} | piezas: {q['pieces']} | tiempo: {r['metrics']['seconds']:.1f} s | tokens de entrada: {r['metrics']['input_tokens']}"))
  story.append(P('Repositorio: '+q['model']['repo']+' | backend: '+q['model']['backend']+' | cuantización: '+q['model']['quant']+' | revisión de caché: '+str(q.get('model_revision') or 'véase manifest_v2.json'),small))
  story.append(P('FEN: '+q['fen']))
  story.append(P('Ejemplos de entrenamiento (en orden): '+(', '.join(q['retrieved_example_ids']) if q['retrieved_example_ids'] else 'ninguno'),small))
  story.append(P(f"JSON estricto: {'si' if r['strict_json'] else 'no'} | esquema tras extraccion: {'si' if ev['schema_correct'] else 'no'} | exactitud tras extraccion: {'si' if ev['semantic_correct'] else 'no'} | posible limite de salida/tiempo: {'si' if r['metrics']['time_or_output_limit_possible'] else 'no'}"))
  heading('Resultado de cada componente')
  obj=ev.get('parsed');board=obj.get('board') if type(obj)==dict else None
  component_rows=[['Componente','Resultado','Esperado','Obtenido']]
  board_status='NO EVALUABLE' if type(board)!=dict else ('CORRECTO' if board==q['reference']['board'] else 'INCORRECTO')
  component_rows.append(['board (piezas)',board_status,f"{len(q['reference']['board'])} piezas",f"{len(board)} entradas" if type(board)==dict else 'No es un objeto'])
  for field in ('turn','castling','en_passant','halfmove_clock','fullmove_number'):
   wanted=q['reference'][field]
   if type(obj)!=dict:component_rows.append([field,'NO EVALUABLE',repr(wanted),'Sin objeto JSON'])
   elif field not in obj:component_rows.append([field,'AUSENTE',repr(wanted),'-'])
   else:
    actual=obj[field];ok=type(actual)==type(wanted) and actual==wanted
    component_rows.append([field,'CORRECTO' if ok else 'INCORRECTO',repr(wanted),repr(actual)])
  table(component_rows,[140,100,100,100])
  heading('Comparacion visual de los tableros')
  story.append(P('Las casillas en rojo son distintas; una casilla roja vacia en el tablero del modelo senala una pieza ausente.',small))
  story.append(board_diagram(q['reference']['board'],board))
  heading('Diferencias de piezas')
  if x['dif'] is None:story.append(P('No evaluable: no se ha podido obtener un objeto de tablero interpretable.'))
  elif not x['dif']:story.append(P('Ninguna: todas las casillas coinciden.'))
  else:
   story.append(P(f"{len(x['dif'])} casillas diferentes. Valores '-' representan ausencia de pieza."))
   table([['Casilla','Esperada','Obtenida','Tipo']]+[[v['casilla'],piece_label(v['esperada']),piece_label(v['obtenida']),v['tipo']] for v in x['dif']],[50,125,125,100])
  heading('Diferencias en otros campos')
  if not x['meta']:story.append(P('Ninguna.'))
  else:table([['Campo','Esperado','Obtenido']]+[[f,repr(a),repr(b)] for f,a,b in x['meta']],[150,115,115])
  heading('Respuesta completa del modelo (texto original)');pre(r.get('raw_output') or '[Respuesta vacía]')
  if r.get('reasoning_content'):
   heading('Contenido de razonamiento separado por el servidor');pre(r['reasoning_content'])
  heading('JSON de referencia correcto');pre(json.dumps(q['reference'],indent=2,ensure_ascii=False))
  story.append(PageBreak())
if story and isinstance(story[-1],PageBreak):story.pop()
story.append(PageBreak());heading('Fichas detalladas: respuestas online')
for o in online:
 for item in o['positions']:
  obj=item['response'];ref=item['reference'];board=obj.get('board') if type(obj)==dict else None
  story.append(Paragraph(o['name']+' - '+item['id'],styles['Heading2']));story.append(P('FEN: '+item['fen']))
  story.append(P('Fuente: respuesta facilitada por el usuario. Modelo y versión declarados, sin comprobación independiente. '+('Transcripción normalizada para su lectura.' if o['transforms'] else 'Texto suministrado interpretable como JSON estricto.')))
  story.append(P(f"Esquema: {'correcto' if item['schema_valid'] else 'incorrecto'} | objeto completo: {'correcto' if item['exact_match'] else 'incorrecto'} | tablero: {'correcto' if item['board_match'] else 'incorrecto'}"))
  component=[['Componente','Resultado','Esperado','Obtenido']];state='NO EVALUABLE' if type(board)!=dict else ('CORRECTO' if item['board_match'] else 'INCORRECTO');component.append(['board (piezas)',state,str(len(ref['board']))+' piezas',str(len(board))+' entradas' if type(board)==dict else 'No es un objeto'])
  for field in ('turn','castling','en_passant','halfmove_clock','fullmove_number'):
   wanted=ref[field]
   if type(obj)!=dict:component.append([field,'NO EVALUABLE',repr(wanted),'Sin objeto JSON'])
   elif field not in obj:component.append([field,'AUSENTE',repr(wanted),'-'])
   else:
    actual=obj[field];ok=type(actual)==type(wanted) and actual==wanted;component.append([field,'CORRECTO' if ok else 'INCORRECTO',repr(wanted),repr(actual)])
  table(component,[140,100,100,100]);heading('Comparación visual de los tableros');story.append(board_diagram(ref['board'],board));heading('Diferencias de piezas')
  if type(board)!=dict:story.append(P('No evaluable: tablero no interpretable.'))
  else:
   dif=[]
   for square in sorted(set(board)|set(ref['board']),key=lambda z:(-int(z[1]) if len(z)==2 and z[1].isdigit() else 0,z)):
    a=ref['board'].get(square);b=board.get(square)
    if a!=b:dif.append([square,piece_label(a),piece_label(b),'extra' if a is None else ('ausente' if b is None else 'pieza incorrecta')])
   if dif:table([['Casilla','Esperada','Obtenida','Tipo']]+dif,[50,125,125,100])
   else:story.append(P('Ninguna: todas las casillas coinciden.'))
  heading('Objeto JSON recibido para esta posición');pre(json.dumps(obj,indent=2,ensure_ascii=False) if obj is not None else '[Sin respuesta]')
  heading('JSON de referencia correcto');pre(json.dumps(ref,indent=2,ensure_ascii=False));story.append(PageBreak())
if story and isinstance(story[-1],PageBreak):story.pop()
SimpleDocTemplate(str(path),pagesize=A4,leftMargin=15*mm,rightMargin=15*mm,topMargin=14*mm,bottomMargin=15*mm,title='Memoria piloto RAG FEN a JSON').build(story,onFirstPage=header,onLaterPages=header)
if path.stat().st_size<1000:raise RuntimeError('PDF unexpectedly small')
print('PDF',path,'pruebas',len(data),'bytes',path.stat().st_size,flush=True)

