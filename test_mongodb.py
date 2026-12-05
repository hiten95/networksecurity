from pymongo import MongoClient

uri = "mongodb+srv://donh4347_db_user:hkdon123@cluster0.pn1situ.mongodb.net/?compressors=zlib"
client = MongoClient(uri)
try:
    client.admin.command("ping")
    print("Connected successfully")
    client.close()

except Exception as e:
    raise Exception("The following error occurred: ", e)
