import asyncio, json, os, sys
from pathlib import Path
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
ROOT=Path(__file__).resolve().parents[1]
async def main():
    env=dict(os.environ); env["PYTHONPATH"]=str(ROOT/"src")+os.pathsep+env.get("PYTHONPATH","")
    env["ZERO_IMAGE_MODEL_DIR"]=str(ROOT/"experiments/ae"); env["ZERO_IMAGE_OUTPUT_DIR"]=str(ROOT/"_preview/mcp_out")
    params=StdioServerParameters(command=sys.executable,args=[str(ROOT/"zero_image_mcp/server/zero_image_mcp.py")],env=env,cwd=str(ROOT))
    async with Client(params) as c:
        tools=await c.list_tools(); print("TOOLS:", sorted(t.name for t in tools.tools))
        res=await c.call_tool("generate_image",{"prompt":"a red fox in a snowy forest","width":256,"height":256,"quality":"draft","seed":0,"wait":True})
        kinds=[getattr(x,"type",None) for x in res.content]
        print("CONTENT TYPES:", kinds)
        for x in res.content:
            if getattr(x,"type",None)=="text":
                print("TEXT:", x.text[:400])
            if getattr(x,"type",None)=="image":
                print("IMAGE BLOCK mime:", x.mime_type, "b64 len:", len(x.data))
        st=await c.call_tool("get_engine_status",{}); d=json.loads(st.content[0].text); print("ENGINE available:", d["available"], "ae_step:", d["model"].get("ae_step"), "diff_step:", d["model"].get("diffusion_step"))
        lst=await c.call_tool("list_generated_images",{"limit":5}); d=json.loads(lst.content[0].text); print("LIST count:", d["count"])
asyncio.run(main())
