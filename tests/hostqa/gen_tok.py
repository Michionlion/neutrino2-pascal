# Synthetic tokenizer.json: every byte is a token with its own value as ID. No model files needed.
import json, sys
d=[b for b in range(256) if 33<=b<=126 or 161<=b<=172 or 174<=b<=255]; m={}; n=0
for b in range(256):
    if b in d: m[b]=chr(b)
    else: m[b]=chr(256+n); n+=1
v={m[b]:b for b in range(256)}
for i in range(256,199998): v["Z%d"%i]=i
del v["Z302"]; v["Z300Z301"]=302
sp={"<|message_user|>":200002,"<|message_model|>":200001,"<|message_system|>":200003,"<|content_text|>":200004,"<|content_image|>":200005,
"<|content_model_end_sampling|>":200006,"<|content_thinking|>":200008,"<|end_message|>":200010,"<|message_tool|>":200011,"<|content_xml|>":200012,
"<|content_invoke_tool_json|>":200049,"<|unused_200054|>":200054}
json.dump({"added_tokens":[{"id":i,"content":s} for s,i in sp.items()],"model":{"vocab":v,"merges":["Z300 Z301"]}},open(sys.argv[1],"w"),ensure_ascii=False)
