from jax_forge.simulation_library.hammer import Hammer
import uuid
import sqlite3
import glob


class DBMS:
    def __init__(self, db_name = 'jax_forge/data_storage/database.db'):
        file_pattern = "**/jax-forge/**/*.db"
        files = glob.glob(file_pattern, recursive=True)
        self.current_series = None
        self.conn = sqlite3.connect(files[0])


    def __del__(self):
        self.conn.close()
        print('Database connection closed.')

    def get_mesh(self) -> 'dict[str,object]':
        # Get mesh data from the database 
        if self.current_series is None:
            print("No series started")
            return
        if self.current_step == 0:
            query = f"SELECT start_mesh from part_series WHERE id = \'{self.current_series}\'"
            with self.conn.cursor() as cur:
                cur.execute(query)
                mesh = cur.fetchone()
                return mesh[0]
        else:
            query = f"SELECT result FROM strike WHERE series_id = \'{self.current_series}\' AND step_number = {self.current_step}"
            with self.conn.cursor() as cur:
                cur.execute(query)
                mesh = cur.fetchone()
                return mesh[0]
        
    def get_target_mesh(self, mesh_id: int) -> 'dict[str,object]':
        print("getting target mesh with id ", mesh_id)
        # Get mesh data from the database 
        query = f"SELECT mesh_definition FROM target_meshes WHERE id = {mesh_id}"
        with self.conn.cursor() as cur:
            cur.execute(query)
            mesh = cur.fetchone()
            return mesh[0]

    def get_hammer(self, hammer_id: int) -> 'Hammer':
        # Get hammer data from the database 
        query = f"SELECT * FROM hammers WHERE id = {hammer_id}"
        with self.conn.cursor() as cur:
            cur.execute(query)
            hammer = cur.fetchone()
            hammer_object = Hammer(hammer[1], hammer[2], hammer[3])
            return hammer_object
        
    def record_action(self,
                      position: 'list[int]',
                      rotation: 'list[int]', 
                      result: 'dict[str,object]', 
                      current_series = None, 
                      current_step = None) -> bool:
        if current_series is None:
            self.current_step += 1 # Increment step counter
            current_series = self.current_series
            current_step = self.current_step
        query = f"INSERT INTO strike (position, rotation, result, step_number, series_id)\
            VALUES (array{position}, array{rotation}, {result}, \'{current_step}\', \'{current_series}\')"
        print("query set")
        with self.conn.cursor() as cur:
            cur.execute(query)
            self.conn.commit()
            return True
        
    def start_series(self, part_id: str, start_mesh: dict, target_mesh_id: int, hammer_id: int) -> bool:
        if part_id == None:
            part_id = str(uuid.uuid4())
            self.current_series = part_id
        #check if series exists
        query = f"SELECT count(*) FROM part_series WHERE id = \'{part_id}\'"
        with self.conn.cursor() as cur:
            cur.execute(query)
            if cur.fetchone()[0] > 0:
                self.swap_series(part_id)
                return False
        # Record the start of a series in the database 
        self.current_series = part_id
        self.current_step = 0 # Reset step counter
        query = f"INSERT INTO part_series (id, start_mesh, target_mesh_id, hammer_id) VALUES \
            (\'{self.current_series}\',{start_mesh}, {target_mesh_id}, {hammer_id})"
        with self.conn.cursor() as cur:
            cur.execute(query)
            self.conn.commit()
            return True
        
    def end_series(self, score: float) -> bool:
        # Record the end of a series in the database 
        query = f"UPDATE part_series SET score = {score} WHERE id = \'{self.current_series}\'"
        with self.conn.cursor() as cur:
            cur.execute(query)
            self.conn.commit()
            return True
    def undo_strike(self):
        # Undo the last strike in the database
        query = f"DELETE FROM strike WHERE series_id = \'{self.current_series}\' AND step_number = {self.current_step}"
        with self.conn.cursor() as cur:
            cur.execute(query)
            self.conn.commit()
        #return mesh from before the last strike
        self.current_step -= 1
        if self.current_step < 1:
            query = f"SELECT start_mesh FROM part_series WHERE id = \'{self.current_series}\'"
        else:
            query = f"SELECT result FROM strike WHERE series_id = \'{self.current_series}\' AND step_number = {self.current_step}"
        with self.conn.cursor() as cur:
            cur.execute(query)
            mesh = cur.fetchone()
            return mesh[0]

    def swap_series(self, series_id: str):
        # Swap to a different series
        print("swapping to series ", series_id)
        self.current_series = series_id
        # Get the current step
        query = f"SELECT count(*) FROM strike WHERE series_id = \'{self.current_series}\'"
        with self.conn.cursor() as cur:
            cur.execute(query)
            self.current_step = cur.fetchone()[0]

    def get_series(self, id:str) -> 'list[dict[str,object]]':
        # Get all series
        query = f"SELECT start_mesh FROM part_series WHERE id = \'{id}\'"
        with self.conn.cursor() as cur:
            cur.execute(query)
            start = cur.fetchone()

        query = f"SELECT result, position, rotation FROM strike WHERE series_id = \'{id}\' ORDER BY step_number"
        with self.conn.cursor() as cur:
            cur.execute(query)
            series = cur.fetchall()
            start[0]["steps"] = 1
            points = [start[0]["points"]]
            start[0]["points"] = points
            return  series
        
    def get_series_ids(self):
        # Get all series ids
        query = f"SELECT id FROM part_series"
        with self.conn.cursor() as cur:
            cur.execute(query)
            series_ids = cur.fetchall()
            return series_ids
        
    def get_hammer_used(self) -> 'Hammer':
        # Get the hammer used in the current series
        query = f"SELECT hammer_id FROM part_series WHERE id = \'{self.current_series}\'"
        with self.conn.cursor() as cur:
            cur.execute(query)
            hammer_id = cur.fetchone()
            return self.get_hammer(hammer_id[0])

    
