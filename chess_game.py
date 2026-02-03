import chess
import pygame
import math
import time
from typing import List, Optional

# Initialize pygame
pygame.init()

# Constants
BOARD_SIZE = 600
SQ_SIZE = BOARD_SIZE // 8
PANEL_HEIGHT = 60
WIDTH, HEIGHT = BOARD_SIZE, BOARD_SIZE + PANEL_HEIGHT
MAX_FPS = 30
IMAGES = {}
AI_MOVE_DELAY = 0.7

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
LIGHT_SQ = (240, 217, 181)
DARK_SQ = (181, 136, 99)
HIGHLIGHT = (255, 200, 0, 200)
SELECT_HIGHLIGHT = (100, 100, 255, 200)
MOVE_HIGHLIGHT = (100, 255, 100, 200)
PANEL_COLOR = (240, 240, 240)
PLAYER_COLOR = (50, 150, 50)
AI_COLOR = (200, 50, 50)

# Piece values
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

# Piece-square tables (simplified)
PAWN_TABLE = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0
]


class ChessEngine:
    def __init__(self):
        self.board = chess.Board()
        self.selected_square = None
        self.player_clicks = []
        self.ai_thinking = False
        self.ai_move_time = 0
        self.last_ai_move = None
        self.user_moved = False

    def evaluate_board(self) -> float:
        """Comprehensive board evaluation"""
        if self.board.is_checkmate():
            return -math.inf if self.board.turn else math.inf
        if self.board.is_stalemate() or self.board.is_insufficient_material():
            return 0

        # Material score
        score = 0
        for piece_type in PIECE_VALUES:
            score += len(self.board.pieces(piece_type, chess.WHITE)) * PIECE_VALUES[piece_type]
            score -= len(self.board.pieces(piece_type, chess.BLACK)) * PIECE_VALUES[piece_type]

        # Mobility score
        mobility = len(list(self.board.legal_moves))
        score += mobility * 0.1

        # Center control bonus
        center_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
        for square in center_squares:
            piece = self.board.piece_at(square)
            if piece:
                if piece.color == chess.WHITE:
                    score += 5
                else:
                    score -= 5

        return score if self.board.turn == chess.WHITE else -score

    def evaluate_king_safety(self, color: chess.Color) -> float:
        """Evaluate king safety for given color"""
        king_square = self.board.king(color)
        if king_square is None:
            return 0

        safety_score = 0
        attacker_color = not color

        # Penalize based on number of attackers
        safety_score -= 2 * len(self.board.attackers(attacker_color, king_square))

        # Bonus for pawn shield
        pawn_shield = 0
        king_file = chess.square_file(king_square)
        rank_offset = 1 if color == chess.WHITE else -1
        for rank in [chess.square_rank(king_square) + rank_offset, 
                    chess.square_rank(king_square) + 2 * rank_offset]:
            for file_offset in [-1, 0, 1]:
                file = king_file + file_offset
                if 0 <= file < 8 and 0 <= rank < 8:
                    square = chess.square(file, rank)
                    if self.board.piece_at(square) == chess.Piece(chess.PAWN, color):
                        pawn_shield += 1
        safety_score += pawn_shield * 5

        return safety_score

    def evaluate_pawn_structure(self, color: chess.Color) -> float:
        """Evaluate pawn structure for given color"""
        pawns = self.board.pieces(chess.PAWN, color)
        score = 0

        # Penalize doubled pawns
        for file in range(8):
            file_pawns = len([p for p in pawns if chess.square_file(p) == file])
            if file_pawns > 1:
                score -= 10 * (file_pawns - 1)

        # Penalize isolated pawns
        for pawn in pawns:
            file = chess.square_file(pawn)
            has_adjacent_pawn = False
            for adj_file in [file - 1, file + 1]:
                if 0 <= adj_file < 8:
                    if any(p for p in pawns if chess.square_file(p) == adj_file):
                        has_adjacent_pawn = True
                        break
            if not has_adjacent_pawn:
                score -= 20

        return score

    def minimax(self, depth: int, alpha: float, beta: float, maximizing_player: bool) -> float:
        """Minimax with Alpha-Beta pruning"""
        if depth == 0 or self.board.is_game_over():
            return self.evaluate_board()

        legal_moves = self.order_moves(list(self.board.legal_moves))
        
        if maximizing_player:
            max_eval = -math.inf
            for move in legal_moves:
                self.board.push(move)
                eval = self.minimax(depth-1, alpha, beta, False)
                self.board.pop()
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = math.inf
            for move in legal_moves:
                self.board.push(move)
                eval = self.minimax(depth-1, alpha, beta, True)
                self.board.pop()
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
                return min_eval
    def order_moves(self, moves: List[chess.Move]) -> List[chess.Move]:
        """Order moves to improve alpha-beta pruning efficiency"""
        scored_moves = []
        for move in moves:
            score = 0
            
            # Prioritize captures (MVV-LVA: Most Valuable Victim - Least Valuable Attacker)
            if self.board.is_capture(move):
                captured = self.board.piece_at(move.to_square)
                attacker = self.board.piece_at(move.from_square)
                if captured and attacker:
                    score += 10 * PIECE_VALUES[captured.piece_type] - PIECE_VALUES[attacker.piece_type]
            
            # Prioritize checks
            self.board.push(move)
            if self.board.is_check():
                score += 50
            self.board.pop()
            
            # Prioritize promotions
            if move.promotion:
                score += PIECE_VALUES[move.promotion]
            
            # Small bonus for center control
            to_sq = move.to_square
            if to_sq in [chess.D4, chess.E4, chess.D5, chess.E5]:
                score += 5
            
            scored_moves.append((score, move))
        
        # Sort by score descending
        scored_moves.sort(reverse=True, key=lambda x: x[0])
        return [move for (score, move) in scored_moves]
    def find_best_move(self, depth: int) -> chess.Move:
        """Find the best move using minimax with alpha-beta pruning"""
        best_move = None
        best_value = -math.inf
        alpha = -math.inf
        beta = math.inf
        
        legal_moves = self.order_moves(list(self.board.legal_moves))
        
        for move in legal_moves:
            self.board.push(move)
            board_value = -self.minimax(depth-1, -beta, -alpha, False)
            self.board.pop()
            
            if board_value > best_value or best_move is None:
                best_value = board_value
                best_move = move
            
            alpha = max(alpha, board_value)
            if alpha >= beta:
                break
        
        return best_move or list(self.board.legal_moves)[0]

    def handle_click(self, row: int, col: int) -> bool:
        """Handle player move and trigger AI response"""
        if self.ai_thinking:
            return False
            
        square = chess.square(col, 7 - row)
        
        if self.selected_square == square:
            self.selected_square = None
            self.player_clicks = []
            return False
            
        if self.selected_square is None:
            piece = self.board.piece_at(square)
            if piece and piece.color == self.board.turn:
                self.selected_square = square
                self.player_clicks = [square]
                return False
        else:
            move = chess.Move(self.selected_square, square)
            # Handle pawn promotion (fixed parenthesis issue)
            if (self.board.piece_at(self.selected_square).piece_type == chess.PAWN and 
                chess.square_rank(square) in [0, 7]):
                move = chess.Move(self.selected_square, square, promotion=chess.QUEEN)
                
            if move in self.board.legal_moves:
                self.board.push(move)
                self.selected_square = None
                self.player_clicks = []
                self.user_moved = True
                
                if not self.board.is_game_over() and self.board.turn == chess.BLACK:
                    self.ai_thinking = True
                    self.ai_move_time = time.time() + AI_MOVE_DELAY
                return True
            else:
                piece = self.board.piece_at(square)
                if piece and piece.color == self.board.turn:
                    self.selected_square = square
                    self.player_clicks = [square]
                return False

def load_images():
    """Load chess piece images with text fallback"""
    pieces = ['p', 'r', 'n', 'b', 'k', 'q', 'P', 'R', 'N', 'B', 'K', 'Q']
    for piece in pieces:
        try:
            img_name = f"{'w' if piece.isupper() else 'b'}{piece.lower()}"
            IMAGES[piece] = pygame.transform.scale(
                pygame.image.load(f"images/{img_name}.png"), 
                (SQ_SIZE, SQ_SIZE))
        except:
            font = pygame.font.SysFont('Arial', SQ_SIZE-10, bold=True)
            color = WHITE if piece.isupper() else BLACK
            IMAGES[piece] = font.render(piece, True, color)

def draw_board(screen):
    """Draw chess board"""
    for r in range(8):
        for c in range(8):
            color = LIGHT_SQ if (r + c) % 2 == 0 else DARK_SQ
            pygame.draw.rect(screen, color, pygame.Rect(c*SQ_SIZE, r*SQ_SIZE, SQ_SIZE, SQ_SIZE))

def draw_pieces(screen, board):
    """Draw chess pieces"""
    for r in range(8):
        for c in range(8):
            piece = board.piece_at(chess.square(c, 7-r))
            if piece:
                if isinstance(IMAGES[piece.symbol()], pygame.Surface):
                    if IMAGES[piece.symbol()].get_width() == SQ_SIZE:
                        screen.blit(IMAGES[piece.symbol()], pygame.Rect(c*SQ_SIZE, r*SQ_SIZE, SQ_SIZE, SQ_SIZE))
                    else:
                        text_rect = IMAGES[piece.symbol()].get_rect(center=(c*SQ_SIZE + SQ_SIZE//2, r*SQ_SIZE + SQ_SIZE//2))
                        screen.blit(IMAGES[piece.symbol()], text_rect)

def draw_highlights(screen, engine):
    """Highlight selected squares and possible moves"""
    if engine.last_ai_move and not engine.user_moved:
        col = chess.square_file(engine.last_ai_move.from_square)
        row = 7 - chess.square_rank(engine.last_ai_move.from_square)
        s = pygame.Surface((SQ_SIZE, SQ_SIZE), pygame.SRCALPHA)
        s.fill(HIGHLIGHT)
        screen.blit(s, (col*SQ_SIZE, row*SQ_SIZE))
        
        col = chess.square_file(engine.last_ai_move.to_square)
        row = 7 - chess.square_rank(engine.last_ai_move.to_square)
        s = pygame.Surface((SQ_SIZE, SQ_SIZE), pygame.SRCALPHA)
        s.fill(HIGHLIGHT)
        screen.blit(s, (col*SQ_SIZE, row*SQ_SIZE))
    
    if engine.selected_square:
        col = chess.square_file(engine.selected_square)
        row = 7 - chess.square_rank(engine.selected_square)
        s = pygame.Surface((SQ_SIZE, SQ_SIZE), pygame.SRCALPHA)
        s.fill(SELECT_HIGHLIGHT)
        screen.blit(s, (col*SQ_SIZE, row*SQ_SIZE))
        
        for move in engine.board.legal_moves:
            if move.from_square == engine.selected_square:
                col = chess.square_file(move.to_square)
                row = 7 - chess.square_rank(move.to_square)
                s = pygame.Surface((SQ_SIZE, SQ_SIZE), pygame.SRCALPHA)
                s.fill(MOVE_HIGHLIGHT)
                screen.blit(s, (col*SQ_SIZE, row*SQ_SIZE))

def draw_turn_panel(screen, engine):
    """Draw turn indicator panel"""
    pygame.draw.rect(screen, PANEL_COLOR, (0, BOARD_SIZE, WIDTH, PANEL_HEIGHT))
    
    font = pygame.font.SysFont("Arial", 24, bold=True)
    
    if engine.board.turn == chess.WHITE:
        text = "YOUR TURN (WHITE)"
        color = PLAYER_COLOR
    else:
        if engine.ai_thinking:
            text = "AI THINKING..."
            color = AI_COLOR
        else:
            text = "AI'S TURN (BLACK)"
            color = AI_COLOR
    
    move_text = f"Move {engine.board.fullmove_number}"
    move_surface = font.render(move_text, True, BLACK)
    screen.blit(move_surface, (10, BOARD_SIZE + PANEL_HEIGHT//2 - move_surface.get_height()//2))
    
    turn_surface = font.render(text, True, color)
    screen.blit(turn_surface, (WIDTH - turn_surface.get_width() - 10, BOARD_SIZE + PANEL_HEIGHT//2 - turn_surface.get_height()//2))

def draw_game_state(screen, engine):
    """Draw complete game state"""
    draw_board(screen)
    draw_highlights(screen, engine)
    draw_pieces(screen, engine.board)
    draw_turn_panel(screen, engine)

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Chess AI")
    clock = pygame.time.Clock()
    engine = ChessEngine()
    load_images()
    
    while True:
        if engine.ai_thinking and time.time() >= engine.ai_move_time:
            ai_move = engine.find_best_move(depth=3)
            engine.board.push(ai_move)
            engine.last_ai_move = ai_move
            engine.ai_thinking = False
            engine.user_moved = False
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    engine = ChessEngine()
                elif event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    return
            
            if event.type == pygame.MOUSEBUTTONDOWN and not engine.ai_thinking:
                if engine.board.turn == chess.WHITE:
                    location = event.pos
                    if 0 <= location[0] < BOARD_SIZE and 0 <= location[1] < BOARD_SIZE:
                        col = location[0] // SQ_SIZE
                        row = location[1] // SQ_SIZE
                        engine.handle_click(row, col)
        
        draw_game_state(screen, engine)
        
        if engine.board.is_game_over():
            s = pygame.Surface((BOARD_SIZE, BOARD_SIZE), pygame.SRCALPHA)
            s.fill((0, 0, 0, 180))
            screen.blit(s, (0, 0))
            
            font = pygame.font.SysFont("Arial", 36, bold=True)
            if engine.board.is_checkmate():
                result = "You win!" if engine.board.turn == chess.BLACK else "AI wins!"
            else:
                result = "Draw!"
            
            text = font.render(f"GAME OVER - {result}", True, WHITE)
            text_rect = text.get_rect(center=(BOARD_SIZE//2, BOARD_SIZE//2 - 20))
            screen.blit(text, text_rect)
            
            restart_text = font.render("Press R to restart", True, WHITE)
            restart_rect = restart_text.get_rect(center=(BOARD_SIZE//2, BOARD_SIZE//2 + 20))
            screen.blit(restart_text, restart_rect)
        
        pygame.display.flip()
        clock.tick(MAX_FPS)

if __name__ == "__main__":
    main()